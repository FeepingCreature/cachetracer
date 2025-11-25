# CacheTracer Design Decisions

## CPU Raymarching vs GPU Raymarching

### Decision: Raymarching is done on CPU, not in shaders

**Rationale:**

CPU raymarching allows us to implement sophisticated rendering algorithms that would be difficult or impossible to express in GPU shaders:

1. **Recursive cone tracing** - Multiple bounces, reflections, and global illumination
2. **Adaptive sampling** - Dynamic quality adjustment based on scene complexity
3. **Complex SDF evaluation** - Arbitrary D code with full language features
4. **Debugging** - Step through raymarching logic with a debugger
5. **Flexibility** - Easy to experiment with new algorithms without shader recompilation

**What the GPU is good at:**

- **MLP evaluation** - Parallel matrix operations, perfect for neural networks
- **Positional encoding** - Sin/cos operations run efficiently in parallel
- **State aggregation** - Combining learned features from coarse pass

**Architecture:**

```
CPU: Raymarch (sophisticated algorithms)
  ↓
  Hit positions per pixel
  ↓
GPU Coarse Pass: MLP on tile centers → State vectors (8 channels per tile)
  ↓
GPU Fine Pass: Per-pixel MLP with [state, exact_position_encoding] → RGB
```

**Key insight:** The CPU computes *geometry* (where rays hit), the GPU computes *learned appearance* (what color those hits should be).

This separation allows:
- CPU to evolve raymarching algorithms independently
- GPU to focus purely on neural network inference
- No complex control flow in shaders (better performance)
- Easy A/B testing of different raymarching strategies

**Trade-offs:**

- **Con:** CPU→GPU transfer of hit positions (mitigated by uploading once per frame)
- **Pro:** Unlocks advanced rendering techniques (cone tracing, path tracing, etc.)
- **Pro:** Simpler shaders = faster compilation, easier debugging
- **Pro:** Can leverage all of D's language features for raymarching

**Future work:**

Once we have cone tracing working on CPU, we can train the MLP to predict:
- Indirect lighting (light bouncing off surfaces)
- Glossy reflections (view-dependent effects)
- Volumetric scattering (fog, smoke)

All of these are much easier to implement with CPU raymarching than trying to fit them into shader constraints.
