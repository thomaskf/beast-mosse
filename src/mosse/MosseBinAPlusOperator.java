package mosse;

import beast.base.core.Description;
import beast.base.core.Input;
import beast.base.evolution.tree.Node;
import beast.base.evolution.tree.TreeInterface;
import beast.base.inference.Operator;
import beast.base.inference.parameter.IntegerParameter;
import beast.base.util.Randomizer;

// A+ move (doc 261126 section 6.1): resample one internal node's rate bin from
//   q(i) ~ pDiff(b_parent -> i) * prod_children f_child[i] * lambda(i),
// with rho(i) in place of pDiff at the root. Every child edge factor is already cached
// because the children's bins do not move, so the proposal costs no PDE solve.
// q depends only on quantities this move leaves unchanged, so the same vector serves both
// directions and the Hastings ratio is log q(old) - log q(new).
@Description("A+ single-node rate-bin proposal for the binned MoSSE scheme.")
public class MosseBinAPlusOperator extends Operator {

    final public Input<IntegerParameter> binsInput = new Input<>("bins",
            "sampled rate bin per internal node", Input.Validate.REQUIRED);

    final public Input<MosseProcessLikelihood> likelihoodInput = new Input<>("likelihood",
            "the binned process likelihood holding the cached edge factors", Input.Validate.REQUIRED);

    private IntegerParameter bins;
    private MosseProcessLikelihood lik;
    private TreeInterface tree;
    private int nLeaves;
    private long coldProposals = 0, totalProposals = 0;

    @Override
    public void initAndValidate() {
        bins = binsInput.get();
        lik = likelihoodInput.get();
        tree = lik.treeInput.get();
        nLeaves = tree.getLeafNodeCount();
    }

    @Override
    public double proposal() {
        totalProposals++;
        Node x = tree.getNode(nLeaves + Randomizer.nextInt(nLeaves - 1)); // an internal node
        double[] w = lik.aPlusWeights(x);
        if (w == null) { // caches cold: no valid q, so make no move
            coldProposals++;
            return Double.NEGATIVE_INFINITY;
        }
        int dim = x.getNr() - nLeaves;
        int oldBin = bins.getValue(dim);
        double s = 0.0;
        for (double v : w) s += v;
        if (!(s > 0.0)) return Double.NEGATIVE_INFINITY;

        double u = Randomizer.nextDouble() * s, c = 0.0;
        int newBin = w.length - 1;
        for (int i = 0; i < w.length; i++) {
            c += w[i];
            if (c >= u) { newBin = i; break; }
        }
        if (newBin == oldBin) return Double.NEGATIVE_INFINITY; // no-op, nothing to accept
        if (!(w[oldBin] > 0.0)) return Double.NEGATIVE_INFINITY; // reverse move impossible

        bins.setValue(dim, newBin);
        return Math.log(w[oldBin]) - Math.log(w[newBin]); // the normaliser cancels
    }

    public String coldRate() {
        return coldProposals + "/" + totalProposals;
    }
}
