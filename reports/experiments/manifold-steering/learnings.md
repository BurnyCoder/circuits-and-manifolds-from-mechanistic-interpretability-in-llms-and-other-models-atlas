# Learnings: Steering along manifolds

- Check task accuracy first. The pre-stated prompt was answered correctly too rarely, and both steering paths collapsed to the same output.
- An endpoint check (does writing day j's centroid make the model say j?) shows where steering can work at all. Below layer 22 it almost never worked (0% at layers 12 and 16, 7% at layer 20; `endpoint_by_layer`), even replacing the whole residual.
- **A metric needs a unit test with a known answer.** `-np.log(bc).min()` is the distance to the farthest manifold point;
  the intended nearest-point distance is `(-np.log(bc)).min()`. The bug turned a pass into a fail for two review rounds
  and even prompted a wrong caveat ("E_BC may be dominated by how sharp distributions are"). A point placed on the
  manifold must have distance 0; that test now exists (independent audit, 2026-11-29).
