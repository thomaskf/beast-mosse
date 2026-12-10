import beast.base.evolution.tree.Node;
import beast.base.evolution.tree.Tree;
import beast.base.evolution.tree.TreeParser;
import beast.base.inference.parameter.RealParameter;
import mosse.SubstAgesJointOperator;

/** Checks the joint operator: what it scales, what it leaves alone, the subst leg,
 *  the Hastings term, and that applying the inverse factor returns the start state. */
public class TestSubstAgesJoint {

	static double[] heights(Tree t) {
		Node[] n = t.getNodesAsArray();
		double[] h = new double[n.length];
		for (int i = 0; i < n.length; i++) h[i] = n[i].getHeight();
		return h;
	}

	static void check(String what, boolean ok) {
		System.out.println((ok ? "PASS  " : "FAIL  ") + what);
		if (!ok) System.exit(1);
	}

	public static void main(String[] args) {
		String nw = "(((A:1.0,B:1.0):2.0,(C:2.5,D:2.5):0.5):3.0,(E:4.0,F:4.0):2.0):0.0;";
		TreeParser tree = new TreeParser();
		tree.initByName("newick", nw, "IsLabelledNewick", true, "adjustTipHeights", false);
		RealParameter subst = new RealParameter("-3.91202300542815");
		subst.setBounds(-20.0, 20.0);

		final double slope = -1.09;
		SubstAgesJointOperator op = new SubstAgesJointOperator();
		op.initByName("subst", subst, "tree", tree, "ridgeSlope", slope,
			"scaleFactor", 0.8, "weight", 1.0);

		double[] h0 = heights(tree);
		double s0 = subst.getValue();
		double root0 = tree.getRoot().getHeight();
		int k = 0; double sum = 0.0;
		for (Node n : tree.getNodesAsArray())
			if (!n.isLeaf() && !n.isRoot()) { sum += n.getHeight(); k++; }
		double mean0 = sum / k;

		double logHR = op.proposal();
		if (logHR == Double.NEGATIVE_INFINITY) { System.out.println("rejected, rerun"); return; }

		// recover c from any scaled node
		double c = Double.NaN;
		Node[] nodes = tree.getNodesAsArray();
		for (int i = 0; i < nodes.length; i++)
			if (!nodes[i].isLeaf() && !nodes[i].isRoot()) { c = nodes[i].getHeight() / h0[i]; break; }
		System.out.printf("k=%d  meanAge0=%.6f  c=%.8f  logHR=%.8f%n", k, mean0, c, logHR);

		boolean scaled = true, tips = true;
		for (int i = 0; i < nodes.length; i++) {
			if (nodes[i].isLeaf() || nodes[i].isRoot())
				tips &= Math.abs(nodes[i].getHeight() - h0[i]) < 1e-12;
			else
				scaled &= Math.abs(nodes[i].getHeight() - c * h0[i]) < 1e-12;
		}
		check("every internal non-root age scaled by one common c", scaled);
		check("root and tips untouched", tips);
		check("root height identical", tree.getRoot().getHeight() == root0);

		double expS = s0 + slope * (c - 1.0) * mean0;
		check("subst shifted by ridgeSlope*(c-1)*meanAge",
			Math.abs(subst.getValue() - expS) < 1e-12);
		check("logHR == (k-2)*log(c)",
			Math.abs(logHR - (k - 2) * Math.log(c)) < 1e-12);

		// reverse: apply the same rule with 1/c from the new state
		double sum1 = 0.0;
		for (Node n : tree.getNodesAsArray())
			if (!n.isLeaf() && !n.isRoot()) sum1 += n.getHeight();
		double mean1 = sum1 / k;
		double sBack = subst.getValue() + slope * (1.0 / c - 1.0) * mean1;
		boolean back = true;
		for (int i = 0; i < nodes.length; i++)
			if (!nodes[i].isLeaf() && !nodes[i].isRoot())
				back &= Math.abs(nodes[i].getHeight() / c - h0[i]) < 1e-12;
		check("inverse factor returns every age to its start", back);
		check("inverse factor returns subst to its start (|d|<1e-12), d=" + (sBack - s0),
			Math.abs(sBack - s0) < 1e-12);
		System.out.println("all checks passed");
	}
}
