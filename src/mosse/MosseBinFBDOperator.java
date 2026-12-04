package mosse;

import java.util.ArrayList;
import java.util.List;

import beast.base.core.Description;
import beast.base.core.Input;
import beast.base.evolution.tree.Node;
import beast.base.evolution.tree.TreeInterface;
import beast.base.inference.Operator;
import beast.base.inference.parameter.IntegerParameter;
import beast.base.util.Randomizer;

// FBD block move (doc 261126 section 6.2): pick a clade root x, keep its bin, and resample every
// internal descendant jointly from the pure-diffusion reference measure
//   Q(block) ~ prod_internal-edges pDiff_e * prod_tip-edges F_T,e * prod_nodes lambda,
// sampled exactly by a backward message pass in reverse preorder then a forward sample in
// preorder. No PDE solve: pDiff is tabulated and the tip curves are cached.
// Q is built only from pDiff, lambda, the tip curves and b_x, none of which this move changes,
// so the same tables score both directions and the Hastings ratio is log Q(old) - log Q(new).
@Description("FBD clade rate-bin proposal for the binned MoSSE scheme.")
public class MosseBinFBDOperator extends Operator {

    final public Input<IntegerParameter> binsInput = new Input<>("bins",
            "sampled rate bin per internal node", Input.Validate.REQUIRED);

    final public Input<MosseProcessLikelihood> likelihoodInput = new Input<>("likelihood",
            "the binned process likelihood holding the cached tip curves", Input.Validate.REQUIRED);

    // section 6.3: sizes 7-14 accept about once in a thousand at our branch-length error
    final public Input<Integer> maxCladeSizeInput = new Input<>("maxCladeSize",
            "largest number of internal descendants resampled in one block", 6);

    private IntegerParameter bins;
    private MosseProcessLikelihood lik;
    private TreeInterface tree;
    private int nLeaves, maxClade;
    private long coldProposals = 0, totalProposals = 0;

    @Override
    public void initAndValidate() {
        bins = binsInput.get();
        lik = likelihoodInput.get();
        tree = lik.treeInput.get();
        nLeaves = tree.getLeafNodeCount();
        maxClade = maxCladeSizeInput.get();
    }

    // internal strict descendants of x, in preorder
    private void collect(Node x, List<Node> out) {
        for (int k = 0; k < x.getChildCount(); k++) {
            Node c = x.getChild(k);
            if (!c.isLeaf()) { out.add(c); collect(c, out); }
        }
    }

    @Override
    public double proposal() {
        totalProposals++;
        // the eligible set depends on the topology only, so the clade choice cancels
        List<Node> roots = new ArrayList<>();
        List<Node> scratch = new ArrayList<>();
        for (int i = nLeaves; i < tree.getNodeCount(); i++) {
            Node n = tree.getNode(i);
            scratch.clear();
            collect(n, scratch);
            if (scratch.size() >= 1 && scratch.size() <= maxClade) roots.add(n);
        }
        if (roots.isEmpty()) return Double.NEGATIVE_INFINITY;
        Node x = roots.get(Randomizer.nextInt(roots.size()));

        List<Node> block = new ArrayList<>();
        collect(x, block);
        final int nB = lik.numBins(), nb = block.size();
        double[] lam = lik.lambdaRow();
        if (lam == null || nB <= 0) { coldProposals++; return Double.NEGATIVE_INFINITY; }

        int[] pos = new int[tree.getNodeCount()];
        for (int i = 0; i < pos.length; i++) pos[i] = -1;
        for (int bi = 0; bi < nb; bi++) pos[block.get(bi).getNr()] = bi;

        // backward pass. Scaling w to max 1 cancels out of every sampling probability, so it
        // is free, and it is what keeps a six-deep product off the underflow floor.
        double[][] w = new double[nb][], psi = new double[nb][];
        for (int bi = nb - 1; bi >= 0; bi--) {
            Node n = block.get(bi);
            double[] wn = new double[nB];
            System.arraycopy(lam, 0, wn, 0, nB);
            for (int k = 0; k < n.getChildCount(); k++) {
                Node c = n.getChild(k);
                double[] g;
                if (c.isLeaf()) {
                    g = lik.cachedEdgeFactor(c, -1);
                    if (g == null) { coldProposals++; return Double.NEGATIVE_INFINITY; }
                    g = scaled(g, nB);
                } else {
                    g = psi[pos[c.getNr()]];
                }
                for (int j = 0; j < nB; j++) wn[j] *= g[j];
            }
            for (int j = 0; j < nB; j++) if (!(wn[j] > 0.0) || !Double.isFinite(wn[j])) wn[j] = 0.0;
            wn = scaled(wn, nB);
            w[bi] = wn;
            psi[bi] = lik.pDiffApply(wn, n.getParent().getHeight() - n.getHeight());
        }

        // forward pass: sample the new block and score the old one from the same tables
        int xBin = lik.binOfNode(x);
        int[] oldBin = new int[nb], newBin = new int[nb];
        double logQnew = 0.0, logQold = 0.0;
        boolean moved = false;
        for (int bi = 0; bi < nb; bi++) {
            Node n = block.get(bi);
            Node par = n.getParent();
            int pb = pos[par.getNr()];
            oldBin[bi] = lik.binOfNode(n);
            int parNew = (pb < 0) ? xBin : newBin[pb];
            int parOld = (pb < 0) ? xBin : oldBin[pb];
            double t = par.getHeight() - n.getHeight();

            double[] row = lik.pDiff(parNew, t);
            double zNew = psi[bi][parNew];
            if (!(zNew > 0.0)) return Double.NEGATIVE_INFINITY;
            double u = Randomizer.nextDouble() * zNew, c = 0.0;
            int j = -1;
            for (int i = 0; i < nB; i++) {
                c += row[i] * w[bi][i];
                if (c >= u) { j = i; break; }
            }
            if (j < 0 || !(row[j] * w[bi][j] > 0.0)) return Double.NEGATIVE_INFINITY;
            newBin[bi] = j;
            if (j != oldBin[bi]) moved = true;
            logQnew += Math.log(row[j] * w[bi][j]) - Math.log(zNew);

            double[] rowOld = (parOld == parNew) ? row : lik.pDiff(parOld, t);
            double zOld = psi[bi][parOld];
            double num = rowOld[oldBin[bi]] * w[bi][oldBin[bi]];
            if (!(num > 0.0) || !(zOld > 0.0)) return Double.NEGATIVE_INFINITY; // no reverse move
            logQold += Math.log(num) - Math.log(zOld);
        }
        if (!moved) return Double.NEGATIVE_INFINITY;

        for (int bi = 0; bi < nb; bi++) bins.setValue(block.get(bi).getNr() - nLeaves, newBin[bi]);
        return logQold - logQnew;
    }

    private static double[] scaled(double[] v, int n) {
        double max = 0.0;
        for (int i = 0; i < n; i++) if (v[i] > max) max = v[i];
        if (!(max > 0.0) || max == 1.0) return v;
        double[] o = new double[n];
        for (int i = 0; i < n; i++) o[i] = v[i] / max;
        return o;
    }

    public String coldRate() {
        return coldProposals + "/" + totalProposals;
    }
}
