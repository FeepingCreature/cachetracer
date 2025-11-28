# CacheTracer Design Decisions

## Direct Ray Tracing vs SDF Sphere Tracing

### Decision: Use analytical ray-object intersection, not SDF

**Rationale:**

We originally considered SDF (signed distance fields) for potential distance field learning. However, the current architecture only learns `position → color`, not distance. This means SDF provides no benefit over direct intersection.

**Why direct intersection is superior:**

1. **O(1) per primitive** - Plane intersection is one division, sphere is a quadratic
2. **Exact results** - No iterative epsilon convergence issues
3. **Simpler code** - No sphere tracing loop with 100 iterations
4. **Strictly more general** - You can always wrap an SDF in a ray-object test

**Key insight about caching:**

SDF sphere tracing takes many steps far from surfaces (easy) and tiny steps near surfaces (expensive). A cache would help skip the easy far-from-surface steps. But direct intersection *never does those steps in the first place*. The precision-critical work near surfaces is exactly what direct intersection handles analytically.

**When SDF would be useful:**

- Implicit surfaces with no closed-form intersection (fractals, metaballs)
- Smooth CSG blends between primitives
- Learning the distance field itself (not our current approach)

For explicit geometry, direct intersection + BVH is strictly superior.

---

## CPU Ray Tracing vs GPU Ray Tracing

### Decision: Ray tracing is done on CPU, not in shaders

**Rationale:**

CPU ray tracing allows us to implement sophisticated rendering algorithms that would be difficult or impossible to express in GPU shaders:

1. **Recursive path tracing** - Multiple bounces, reflections, and global illumination
2. **Adaptive sampling** - Dynamic quality adjustment based on scene complexity
3. **Complex geometry** - Arbitrary D code with full language features
4. **Debugging** - Step through tracing logic with a debugger
5. **Flexibility** - Easy to experiment with new algorithms without shader recompilation

**What the GPU is good at:**

- **MLP evaluation** - Parallel matrix operations, perfect for neural networks
- **Positional encoding** - Sin/cos operations run efficiently in parallel
- **State aggregation** - Combining learned features from coarse pass

**Architecture:**

```
CPU: Ray trace (POVRay-style path tracer)
  ↓
  Hit positions per pixel
  ↓
GPU Coarse Pass: MLP on tile centers → State vectors (8 channels per tile)
  ↓
GPU Fine Pass: Per-pixel MLP with [state, exact_position_encoding] → RGB
```

**Key insight:** The CPU computes *geometry* (where rays hit), the GPU computes *learned appearance* (what color those hits should be).

This separation allows:
- CPU to evolve ray tracing algorithms independently
- GPU to focus purely on neural network inference
- No complex control flow in shaders (better performance)
- Easy A/B testing of different tracing strategies

**Trade-offs:**

- **Con:** CPU→GPU transfer of hit positions (mitigated by uploading once per frame)
- **Pro:** Unlocks advanced rendering techniques (path tracing, etc.)
- **Pro:** Simpler shaders = faster compilation, easier debugging
- **Pro:** Can leverage all of D's language features for ray tracing

**Future work:**

Once we have path tracing working on CPU, we can train the MLP to predict:
- Indirect lighting (light bouncing off surfaces)
- Glossy reflections (view-dependent effects)
- Volumetric scattering (fog, smoke)

All of these are much easier to implement with CPU ray tracing than trying to fit them into shader constraints.
