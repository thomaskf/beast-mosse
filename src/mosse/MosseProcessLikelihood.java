package mosse;

import mosseapprox.FFTDiffusionModel;
import mosseapprox.RbarProvider;
import mosseapprox.SubstitutionModel;
import beast.base.core.Description;
import beast.base.core.Input;
import beast.base.evolution.tree.Node;
import beast.base.inference.parameter.IntegerParameter;
import java.util.List;
import java.util.function.DoubleUnaryOperator;
import java.util.function.DoubleBinaryOperator;
import java.util.concurrent.ForkJoinPool;
import java.util.concurrent.RecursiveTask;

// method A process likelihood: Mosse_like(t|M) from the sequence-free flat pass (ROOT_OBS +
// (1-E)^2 survival). Exposes a per-branch rate whose product with the branch time is the exact
// expected substitution count E[N_b] = int E[r(tau)] dtau, computed by a scalar F-downpass that
// re-solves each branch with Xia's moment hierarchy (SubstitutionModel, log-scale c2=exp(r)).
@Description("MoSSE process-only likelihood (method A): flat-pass Mosse_like(t|M), exposes E[N]/t.")
public class MosseProcessLikelihood extends MosseTreeLikelihood implements RbarProvider {

    final public Input<IntegerParameter> binsInput = new Input<>("bins",
            "sampled rate bin per internal node; omit for the density-weighted collapse",
            Input.Validate.OPTIONAL);

    final public Input<Integer> cacheColumnsInput = new Input<>("cacheColumns",
            "cached child-bin columns per branch; 0 disables the branch-curve cache", 8);

    // rho(i) ~ N(subst, rootSd) on the log-rate grid. ROOT_OBS cannot serve as rho: it is
    // dProj/sum(dProj), i.e. data-dependent, so it would not marginalise back.
    final public Input<Double> rootSdInput = new Input<>("rootSd",
            "sd of the root log-rate prior for the binned target", 1.0);

    protected double[] enBar; // per node: E[N_b]/t_b (rate*t = E[N_b])
    protected IntegerParameter bins;
    private int nLeaves;

    // Step 6 caches. Invalidation is by VALUE stamp, not by BEAST dirty flags: a stamp
    // cannot go stale, and it keeps the cache warm across a rejected move's restore.
    private double[][] tipF;      // per leaf: raw F_T
    private long tipStamp;        // subst, beta, epsilon, grid
    private long branchStamp;     // drift, diffusion, lambdas_l, mus_l, grid
    private int[][] colBin;       // per node: cached child bins (-1 = tip terminal)
    private double[][][] colF;    // per node, per slot: normalised parent-end curve
    private double[][][] colEn;   // per node, per slot: meanN over parent bins
    private double[] colH0, colH1; // per node: endpoint heights when cached
    private int[] colNext;        // per node: next slot to overwrite
    private int cacheCols;

    private static long mix(long h, double v) {
        return h * 1000003L + Double.doubleToLongBits(v);
    }

    private static long mix(long h, double[] v) {
        for (double x : v) h = mix(h, x);
        return h;
    }

    // everything solveBranchFM reads except the endpoint heights and the bin key
    private long branchStampNow() {
        long h = mix(17L, treeModel.drift);
        h = mix(h, treeModel.diffusion);
        h = mix(h, dx_l);
        h = mix(h, startSubsRate_l);
        h = mix(h, lambdas_l);
        return mix(h, mus_l);
    }

    private long tipStampNow() {
        long h = mix(17L, tipModel.meanSubstitution.getValue());
        h = mix(h, tipModel.epsilon.getValue());
        for (int i = 0; i < tipModel.beta.getDimension(); i++) h = mix(h, tipModel.beta.getValue(i));
        h = mix(h, dx_l);
        return mix(h, startSubsRate_l);
    }

    // drop what the current parameter values no longer justify
    private void refreshCaches() {
        int n = tree.getNodeCount();
        if (tipF == null || tipF.length != n) {
            tipF = new double[n][];
            tipStamp = 0L;
            branchStamp = 0L;
        }
        cacheCols = Math.max(0, cacheColumnsInput.get());
        if (colBin == null || colBin.length != n) {
            colBin = new int[n][];
            colF = new double[n][][];
            colEn = new double[n][][];
            colH0 = new double[n];
            colH1 = new double[n];
            colNext = new int[n];
            branchStamp = 0L;
        }
        long ts = tipStampNow();
        if (ts != tipStamp) {
            tipStamp = ts;
            for (int i = 0; i < n; i++) tipF[i] = null;
        }
        long bs = branchStampNow();
        if (bs != branchStamp) {
            branchStamp = bs;
            for (int i = 0; i < n; i++) colBin[i] = null;
        }
    }

    // a branch is reusable only if neither endpoint has moved
    private int cacheSlot(Node node, int key) {
        int i = node.getNr();
        if (cacheCols == 0 || colBin[i] == null) return -1;
        if (colH0[i] != node.getHeight() || colH1[i] != node.getParent().getHeight()) {
            colBin[i] = null;
            return -1;
        }
        for (int s = 0; s < colBin[i].length; s++) if (colBin[i][s] == key) return s;
        return -1;
    }

    private void cacheStore(Node node, int key, double[] f, double[] en) {
        int i = node.getNr();
        if (cacheCols == 0) return;
        if (colBin[i] == null) {
            colBin[i] = new int[cacheCols];
            for (int s = 0; s < cacheCols; s++) colBin[i][s] = Integer.MIN_VALUE;
            colF[i] = new double[cacheCols][];
            colEn[i] = new double[cacheCols][];
            colNext[i] = 0;
            colH0[i] = node.getHeight();
            colH1[i] = node.getParent().getHeight();
        }
        int s = colNext[i];
        colBin[i][s] = key;
        colF[i][s] = f;
        colEn[i][s] = en;
        colNext[i] = (s + 1) % cacheCols;
    }

    // internal node Nr is in [nLeaves, 2*nLeaves-2] for any topology
    private int binOf(Node node) {
        return bins.getValue(node.getNr() - nLeaves);
    }

    @Override
    public void initAndValidate() {
        super.initAndValidate();
        bins = binsInput.get();
        nLeaves = tree.getLeafNodeCount();
        if (bins != null) {
            // numEntries_l is only filled by computeLambdaMus, which runs in calculateLogP,
            // so build the pads here or the bounds below would be set from nE = 0
            treeModel.computePadNumEntries(dx_h);
            int m = nLeaves - 1, nE = treeModel.numEntries_l;
            if (bins.getDimension() != m)
                throw new IllegalArgumentException("bins dimension " + bins.getDimension()
                        + " but the tree has " + m + " internal nodes");
            bins.setBounds(0, nE - 1);
        }
        // run the flat pass on the same pool as the E[N] downpass (per-worker native plans)
        if (EN_POOL.getParallelism() > 1) {
            pool = EN_POOL;
            poolFlatWithCapture = true;
        }
    }

    @Override
    protected int threadIndexInPool() {
        Thread t = Thread.currentThread();
        if (t instanceof java.util.concurrent.ForkJoinWorkerThread)
            return ((java.util.concurrent.ForkJoinWorkerThread) t).getPoolIndex();
        return 0;
    }

    @Override
    public double calculateLogP() {
        if (paramsOutOfRange()) {
            logP = Double.NEGATIVE_INFINITY;
            return logP;
        }
        prepareProcessGrid(tree.getRoot());
        captureRootP = true;                         // makeRootFuncMosse fills survDenom, the (1-E)^2 term
        double lp = computeFlatTreeLogLikelihood();
        captureRootP = false;
        sharedRootP = null;
        if (Double.isInfinite(lp)) {
            logP = lp;
            return logP;
        }
        logP = lp - Math.log(survDenom);             // survival conditioning, as in the exact calcLogP
        if (enBar == null || enBar.length != tree.getNodeCount())
            enBar = new double[tree.getNodeCount()];
        refreshCaches();
        computeEN(tree.getRoot());                    // fill enBar via the moment downpass
        for (double v : enBar) if (!Double.isFinite(v)) { logP = Double.NEGATIVE_INFINITY; return logP; }
        if (bins != null) {
            // the edge product replaces the marginalised flat-pass term; the flat pass is still
            // run above because it supplies the root E column the survival term needs
            double[] rho = rootPrior();
            double t = (rho == null) ? Double.NaN : binTargetLogP(rho);
            double d = (rho == null) ? Double.NaN : binSurvLogDenom(rho);
            logP = (Double.isNaN(t) || Double.isNaN(d)) ? Double.NEGATIVE_INFINITY : t - d;
        }
        return logP;
    }

    @Override
    public double getRbar(Node node) {
        return enBar[node.getNr()];
    }

    // Scalar process-density downpass on the low-resolution log-rate grid. Returns the node's
    // normalised F(r); for each non-root node solves the parent branch for E[N_b].
    // Sibling subtrees are independent, so the traversal fork-joins across them; the
    // per-branch CN solves and tip densities are pure (locals only), so this is safe.
    private static final ForkJoinPool EN_POOL = new ForkJoinPool(Math.max(1,
            Integer.getInteger("mosse.enThreads", Runtime.getRuntime().availableProcessors())));

    private double[] computeEN(Node node) {
        return EN_POOL.invoke(new ENTask(node));
    }

    private class ENTask extends RecursiveTask<double[]> {
        final Node node;
        ENTask(Node node) { this.node = node; }
        @Override
        protected double[] compute() {
            final int nE = treeModel.numEntries_l;
            double[] F;
            if (node.isLeaf()) {
                double[] raw = tipF[node.getNr()];
                if (raw == null) {
                    double start = startSubsRate_l + treeModel.padLeft_l * dx_l;
                    raw = tipModel.getTipLikelihoods(getTraits(node), nE, start, dx_l).clone();
                    tipF[node.getNr()] = raw;
                }
                F = raw.clone();
            } else {
                ENTask left = new ENTask(node.getChild(0));
                left.fork();
                double[] fR = new ENTask(node.getChild(1)).compute();
                double[] fL = left.join();
                F = new double[nE];
                for (int i = 0; i < nE; i++) F[i] = lambdas_l[i] * fL[i] * fR[i]; // speciation combine
            }
            normalise(F);
            if (node.isRoot()) return F;
            return solveBranchEN(node, F, nE);
        }
    }

    private double[] solveBranchEN(Node node, double[] F, int nE) {
        final double[] xg = cached_x_l;
        final double t = node.getLength();
        if (t <= 0.0) { enBar[node.getNr()] = 0.0; return F; }

        final double[] fT = F;
        DoubleUnaryOperator fTfun = r -> interp(r, xg, fT, nE);
        DoubleBinaryOperator phi = (r, tau) -> treeModel.drift;
        DoubleBinaryOperator sig2 = (r, tau) -> treeModel.diffusion;
        DoubleUnaryOperator lam = r -> { double[] o = new double[1]; lambdaFunc.getY(new double[]{Math.exp(r)}, o); return o[0]; };
        // the FFT kernel sd sqrt(diffusion*dtau) must cover a grid cell
        int Nt = Math.max(8, (int) Math.ceil(t / deltaT));
        int ntMax = (int) Math.floor(t * treeModel.diffusion / (dx_l * dx_l));
        if (ntMax >= 8) Nt = Math.min(Nt, ntMax);

        if (bins != null) {
            // delta at the child's sampled bin, read at the parent's; a tip keeps F_T.
            // The curve depends on the child bin only, so that is the cache key; meanN is
            // cached whole because it is read at the PARENT's bin, which moves separately.
            int key = node.isLeaf() ? -1 : binOf(node);
            int slot = cacheSlot(node, key);
            double[] upBin, meanN;
            if (slot >= 0) {
                upBin = colF[node.getNr()][slot];
                meanN = colEn[node.getNr()][slot];
            } else {
                double[] term = F;
                if (!node.isLeaf()) {
                    term = new double[nE];
                    term[binOf(node)] = 1.0;
                }
                double[][] out = FFTDiffusionModel.solveBranchFM(
                        treeModel.drift, treeModel.diffusion, lam, mus_l[0], 0.0,
                        node.getHeight(), node.getParent().getHeight(), xg, Nt, term, logScale);
                upBin = out[0]; // RAW: f[i] is the edge factor pTrue_e(b_c | i), needed by
                meanN = out[1]; // the target and the A+/FBD proposal weights, so do not scale it
                cacheStore(node, key, upBin, meanN);
            }
            enBar[node.getNr()] = meanN[binOf(node.getParent())] / t;
            double[] up = upBin.clone(); // the downpass wants it normalised; the cache keeps raw
            normalise(up);
            return up;
        }

        SubstitutionModel.Result res = SubstitutionModel.solveFMeanNVarN(
                phi, sig2, lam, mus_l[0], 0.0, t, xg[0], xg[nE - 1], nE, Nt, fTfun, logScale);

        double num = 0.0, den = 0.0;
        for (int i = 0; i < nE; i++) {
            double fi = res.fCurve[i], mi = res.meanNCurve[i];
            if (fi > 0.0 && Double.isFinite(mi)) { num += mi * fi; den += fi; } // avoid NaN*0 in tails
        }
        double en = (den > 0.0) ? num / den : Double.NaN; // E[N_b], density-weighted
        enBar[node.getNr()] = en / t;
        double[] up = res.fCurve.clone();
        normalise(up);
        return up;
    }

    // rho over bins, normalised
    private double[] rootPrior() {
        int nE = treeModel.numEntries_l;
        double mean = tipModel.meanSubstitution.getValue();
        double sd = rootSdInput.get();
        double[] p = new double[nE];
        double s = 0.0;
        for (int i = 0; i < nE; i++) {
            double z = (cached_x_l[i] - mean) / sd;
            p[i] = Math.exp(-0.5 * z * z);
            s += p[i];
        }
        if (!(s > 0.0)) return null;
        for (int i = 0; i < nE; i++) p[i] /= s;
        return p;
    }

    // The factorised target of the augmented posterior (doc 261126 section 2.1):
    //   rho(b_root) * prod_{non-root c} pTrue_e(b_c | b_parent) * prod_{internal x} lambda(b_x)
    // This REPLACES the flat pass's marginalised process term; summing it over b reconstitutes
    // that term, so adding the two would double count. The Gaussian branch-length factor is
    // supplied separately by ApproxTreeLikelihood through the rbar clock.
    private double binTargetLogP(double[] rho) {
        Node root = tree.getRoot();
        double rp = rho[binOf(root)];
        if (!(rp > 0.0)) return Double.NEGATIVE_INFINITY;
        double lp = Math.log(rp);
        for (Node n : tree.getNodesAsArray()) {
            if (!n.isRoot()) {
                double[] f = cachedEdgeFactor(n, n.isLeaf() ? -1 : binOf(n));
                if (f == null) return Double.NaN; // computeEN must have cached every edge
                double v = f[binOf(n.getParent())];
                if (!(v > 0.0)) return Double.NEGATIVE_INFINITY;
                lp += Math.log(v);
            }
            if (!n.isLeaf()) {
                double lam = lambdas_l[binOf(n)];
                if (!(lam > 0.0)) return Double.NEGATIVE_INFINITY;
                lp += Math.log(lam);
            }
        }
        return lp;
    }

    // survival conditioning under rho rather than under ROOT_OBS
    private double binSurvLogDenom(double[] rho) {
        if (sharedRootE == null) return 0.0;
        double denom = 0.0;
        for (int i = 0; i < rho.length && i < sharedRootE.length; i++) {
            double surv = 1.0 - sharedRootE[i];
            if (surv <= 0.0) continue;
            denom += rho[i] * lambdas_l[i] * surv * surv;
        }
        return (denom > 0.0) ? Math.log(denom) : Double.NaN;
    }

    // pDiff_e(parentBin -> i): the pure-diffusion reference transition, mean r_p + phi*t and
    // sd sqrt(sigma2*t), unnormalised (the proposal normaliser cancels in the ratio).
    // Doc 261126 section 6.3 rule for a branch too short to resolve one grid cell: the whole
    // row underflows, and the t -> 0 limit is a point mass, so snap to the nearest bin.
    // On a uniform grid the kernel depends only on the bin offset, so one band serves every
    // row. kern[0] holds the offset of the band centre; kern[1] is the band, or null when the
    // row underflows and the point-mass limit applies.
    private double[][] pDiffKernel(double t) {
        double sd = Math.sqrt(Math.max(1e-300, treeModel.diffusion * t));
        double shift = treeModel.drift * t;
        int half = (int) Math.ceil((6.0 * sd + Math.abs(shift)) / dx_l) + 1;
        double[] k = new double[2 * half + 1];
        double max = 0.0;
        for (int d = -half; d <= half; d++) {
            double z = (d * dx_l - shift) / sd;
            k[d + half] = Math.exp(-0.5 * z * z);
            if (k[d + half] > max) max = k[d + half];
        }
        double[] meta = new double[]{half, Math.round(shift / dx_l)};
        // a null band means the point-mass limit: either the row underflowed outright, or the
        // spread is under dx/8, where every neighbour carries less than 1e-13 of the mass
        boolean pointMass = !(max > 0.0) || sd < dx_l / 8.0;
        return pointMass ? new double[][]{meta, null} : new double[][]{meta, k};
    }

    // doc 261126 section 6.3: over such an edge the rate cannot move by a whole bin, so parent
    // and child are one sampled unit rather than two nodes the operators can move apart.
    public boolean degenerateEdge(Node n) {
        if (n.isRoot()) return false;
        double t = n.getParent().getHeight() - n.getHeight();
        return Math.sqrt(Math.max(0.0, treeModel.diffusion * t)) < dx_l / 8.0;
    }

    // bin offset the child of a degenerate edge is snapped to, relative to the parent's
    public int snapOffset(Node n) {
        double t = n.getParent().getHeight() - n.getHeight();
        return (int) Math.round(treeModel.drift * t / dx_l);
    }

    // pDiff_e(parentBin -> j): the pure-diffusion reference transition, mean r_p + phi*t and
    // sd sqrt(sigma2*t), unnormalised (the proposal normaliser cancels in the ratio) and
    // truncated to the same band pDiffApply uses, so the two agree exactly.
    public double[] pDiff(int parentBin, double t) {
        int nE = treeModel.numEntries_l;
        double[][] kk = pDiffKernel(t);
        int half = (int) kk[0][0];
        double[] k = kk[1];
        double[] p = new double[nE];
        if (k == null) { // doc 261126 section 6.3: too short to resolve a cell, so a point mass
            int j = parentBin + (int) kk[0][1];
            if (j >= 0 && j < nE) p[j] = 1.0;
            return p;
        }
        int lo = Math.max(0, parentBin - half), hi = Math.min(nE - 1, parentBin + half);
        for (int j = lo; j <= hi; j++) p[j] = k[j - parentBin + half];
        return p;
    }

    // psi(i) = sum_j pDiff(i -> j) * w(j), the FBD backward message step (doc section 6.2)
    public double[] pDiffApply(double[] w, double t) {
        int nE = treeModel.numEntries_l;
        double[][] kk = pDiffKernel(t);
        int half = (int) kk[0][0];
        double[] k = kk[1];
        double[] psi = new double[nE];
        if (k == null) {
            int d0 = (int) kk[0][1];
            for (int i = 0; i < nE; i++) {
                int j = i + d0;
                psi[i] = (j >= 0 && j < nE) ? w[j] : 0.0;
            }
            return psi;
        }
        for (int i = 0; i < nE; i++) {
            double sum = 0.0;
            int lo = Math.max(0, i - half), hi = Math.min(nE - 1, i + half);
            for (int j = lo; j <= hi; j++) sum += k[j - i + half] * w[j];
            psi[i] = sum;
        }
        return psi;
    }

    public int numBins() { return treeModel.numEntries_l; }

    public double[] lambdaRow() { return lambdas_l; }

    public int binOfNode(Node node) { return binOf(node); }

    // A+ proposal weights for the group headed by internal node x (doc 261126 sections 6.1
    // and 6.3). The group is x plus every descendant reachable through a degenerate edge: those
    // nodes share x's bin, so they move with it or not at all. Returns null when a required
    // edge factor is not cached, so the operator can decline rather than guess.
    public double[] aPlusWeights(Node x, List<Node> group) {
        if (x.isLeaf() || cached_x_l == null || lambdas_l == null) return null;
        int nE = treeModel.numEntries_l;
        double[] w;
        if (x.isRoot()) {
            w = rootPrior();
            if (w == null) return null;
            w = w.clone();
        } else {
            w = pDiff(binOf(x.getParent()), x.getParent().getHeight() - x.getHeight());
        }
        for (Node g : group) {
            for (int k = 0; k < g.getChildCount(); k++) {
                Node ch = g.getChild(k);
                // a degenerate child is in the group: its edge factor is a near-constant delta
                // and is left out, which costs acceptance only, never correctness
                if (!ch.isLeaf() && degenerateEdge(ch)) continue;
                double[] f = cachedEdgeFactor(ch, ch.isLeaf() ? -1 : binOf(ch));
                if (f == null) return null;
                for (int i = 0; i < nE; i++) w[i] *= f[i];
            }
            for (int i = 0; i < nE; i++) w[i] *= lambdas_l[i];
        }
        for (int i = 0; i < nE; i++) if (!(w[i] > 0.0) || !Double.isFinite(w[i])) w[i] = 0.0;
        return w;
    }

    // the cached RAW parent-end curve for this node's own edge: f[i] = pTrue_e(b_c | i).
    // Null when the edge is not cached, so callers must fall back to a solve.
    public double[] cachedEdgeFactor(Node node, int childBin) {
        int s = cacheSlot(node, childBin);
        return s < 0 ? null : colF[node.getNr()][s];
    }

    private static void normalise(double[] f) {
        double s = 0.0;
        for (double v : f) s += v;
        if (s > 0.0) for (int i = 0; i < f.length; i++) f[i] /= s;
    }

    private static double interp(double r, double[] xg, double[] f, int n) {
        if (r <= xg[0]) return f[0];
        if (r >= xg[n - 1]) return f[n - 1];
        int lo = 0, hi = n - 1;
        while (hi - lo > 1) { int m = (lo + hi) >>> 1; if (xg[m] <= r) lo = m; else hi = m; }
        double w = (r - xg[lo]) / (xg[hi] - xg[lo]);
        return f[lo] * (1.0 - w) + f[hi] * w;
    }
}
