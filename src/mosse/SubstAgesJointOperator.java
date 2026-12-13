package mosse;

import beast.base.core.Description;
import beast.base.core.Input;
import beast.base.evolution.tree.Node;
import beast.base.evolution.tree.Tree;
import beast.base.inference.Operator;
import beast.base.inference.parameter.RealParameter;
import beast.base.util.Randomizer;

@Description("Scales the internal node ages except the root by c, and shifts subst by "
	+ "ridgeSlope times the resulting change in mean age, so the move travels the rate-time ridge.")
public class SubstAgesJointOperator extends Operator {

	final public Input<RealParameter> substInput = new Input<>("subst",
		"mean log substitution rate", Input.Validate.REQUIRED);
	final public Input<Tree> treeInput = new Input<>("tree",
		"tree whose internal node ages are scaled", Input.Validate.REQUIRED);
	final public Input<Double> ridgeSlopeInput = new Input<>("ridgeSlope",
		"change in subst per unit change in mean age", -1.09);
	final public Input<Double> scaleFactorInput = new Input<>("scaleFactor",
		"scale is drawn uniformly on [scaleFactor, 1/scaleFactor]", 0.95);
	final public Input<Boolean> optimiseInput = new Input<>("optimise",
		"auto-tune scaleFactor", true);

	private RealParameter subst;
	private Tree tree;
	private double ridgeSlope;
	private double scaleFactor;

	@Override
	public void initAndValidate() {
		subst = substInput.get();
		tree = treeInput.get();
		ridgeSlope = ridgeSlopeInput.get();
		scaleFactor = scaleFactorInput.get();
	}

	@Override
	public double proposal() {
		final double c = scaleFactor + Randomizer.nextDouble() * (1.0 / scaleFactor - scaleFactor);

		// mean age before the move
		double sum = 0.0;
		int k = 0;
		for (Node n : tree.getNodesAsArray())
			if (!n.isLeaf() && !n.isRoot()) { sum += n.getHeight(); k++; }
		if (k < 3) return Double.NEGATIVE_INFINITY;
		final double meanAge = sum / k;

		final double v = subst.getValue() + ridgeSlope * (c - 1.0) * meanAge;
		if (v < subst.getLower() || v > subst.getUpper()) return Double.NEGATIVE_INFINITY;

		tree.startEditing(this);
		for (Node n : tree.getNodesAsArray())
			if (!n.isLeaf() && !n.isRoot()) n.setHeight(n.getHeight() * c);

		// scaling keeps the scaled nodes in order, so only the root and tips can bind
		for (Node n : tree.getNodesAsArray())
			if (!n.isRoot() && n.getHeight() >= n.getParent().getHeight())
				return Double.NEGATIVE_INFINITY;

		subst.setValue(v);
		// k heights scaled by one factor, less 2 for the c <-> 1/c kernel
		return (k - 2) * Math.log(c);
	}

	@Override
	public double getCoercableParameterValue() {
		return scaleFactor;
	}

	@Override
	public void setCoercableParameterValue(double value) {
		scaleFactor = Math.max(Math.min(value, 1.0 - 1e-8), 1e-8);
	}

	@Override
	public void optimize(double logAlpha) {
		if (!optimiseInput.get()) return;
		double delta = calcDelta(logAlpha);
		delta += Math.log(1.0 / scaleFactor - 1.0);
		setCoercableParameterValue(1.0 / (Math.exp(delta) + 1.0));
	}
}
