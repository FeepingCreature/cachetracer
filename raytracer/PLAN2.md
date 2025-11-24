# Performance Optimization Plan for Neural Raytracer

## Current Architecture Issues

**Current flow:**
1. CPU raymarches → batch hit positions (CPU array)
2. Upload hit positions to GPU
3. MLP evaluates on GPU → download results to CPU
4. Upload RGB results to texture
5. Display texture

**Problems:**
- Tight coupling: training blocks rendering
- Multiple CPU↔GPU transfers per frame (expensive!)
- MLP results downloaded then re-uploaded
- Can't leverage GPU for full render pipeline

## Optimization Goals

### Phase 1: Decouple Training from Rendering
**Goal:** Train asynchronously so it doesn't block frame rendering

**Strategy:**
- Move training to a separate thread
- Training thread: samples random pixels → trains MLP
- Render thread: uses current MLP weights → renders frame
- Use double-buffering for MLP weights if needed

**Benefits:**
- Render at 60+ FPS even while training
- Training can use larger batches without impacting frame time
- Can train continuously in background

**Implementation:**
1. Create `TrainingThread` class that runs async
2. Share MLP weights via mutex or lockless read
3. Main thread only reads weights, never writes
4. Training thread updates weights at its own pace

---

### Phase 2A: GPU-Only MLP Evaluation (Intermediate)
**Goal:** Keep hit positions on GPU, evaluate MLP on GPU, render directly

**New flow:**
1. GPU compute shader: raymarch scene → write hit positions to buffer
2. GPU compute shader: MLP evaluation on hit buffer → write RGB to texture
3. Display texture (already on GPU)

**Benefits:**
- Eliminate CPU↔GPU transfers for hit positions and colors
- All raymarching and MLP eval happens on GPU
- CPU only coordinates compute dispatches

**Implementation:**
1. Port `raymarch()` to GLSL compute shader
2. Shader writes hit positions to SSBO (Shader Storage Buffer Object)
3. MLP evaluation shader reads hit SSBO, writes to output texture
4. Display texture directly (no downloads)

**Challenges:**
- Need to port positional encoding to GLSL
- Need to port MLP forward pass to GLSL
- MLP weights must stay on GPU (already are)

---

### Phase 2B: Inline MLP Evaluation (Ultimate)
**Goal:** Single shader does raymarching + MLP evaluation in one pass

**New flow:**
1. GPU fragment/compute shader:
   - Raymarch to hit point
   - Apply positional encoding inline
   - Evaluate MLP inline (matrix multiplies + activations)
   - Write RGB directly to output
2. Display output (no intermediate buffers)

**Benefits:**
- Zero intermediate buffers (except MLP weights)
- Maximum cache coherency
- Single shader dispatch per frame
- Fastest possible path

**Implementation:**
1. Generate GLSL shader with:
   - `raymarch()` function
   - `positionalEncoding()` function
   - Inlined MLP forward pass (unrolled loops)
   - All weights as uniforms or SSBO
2. One shader invocation per pixel
3. Directly writes to framebuffer

**Challenges:**
- Large shader (128×128 weight matrices)
- Uniforms may hit size limits → use SSBO for weights
- Need to generate shader code dynamically (or template)

---

## Implementation Roadmap

### Step 1: Async Training (Week 1)
- [ ] Create `TrainingThread` class
- [ ] Move training loop to background thread
- [ ] Add thread-safe weight sharing
- [ ] Main loop only renders, no training
- [ ] Test: rendering FPS should be uncapped

### Step 2: GPU Raymarch Shader (Week 1-2)
- [ ] Write GLSL compute shader for raymarching
- [ ] Input: camera uniforms
- [ ] Output: SSBO with hit positions (or -1 for miss)
- [ ] Test: verify hit positions match CPU raymarch

### Step 3: GPU MLP Evaluation Shader (Week 2)
- [ ] Port positional encoding to GLSL
- [ ] Write GLSL compute shader for MLP forward pass
- [ ] Input: hit positions SSBO + weight SSBOs
- [ ] Output: RGB texture (or framebuffer)
- [ ] Test: verify colors match CPU MLP predictions

### Step 4: Integrate GPU Pipeline (Week 2-3)
- [ ] Connect raymarch → MLP shaders via SSBO
- [ ] Eliminate all CPU downloads
- [ ] Measure performance improvement
- [ ] Target: 60+ FPS at 1080p

### Step 5: Inline Everything (Week 3-4)
- [ ] Write single uber-shader with raymarch + MLP
- [ ] Generate shader code programmatically
- [ ] Embed weights as SSBO
- [ ] Test: should be fastest of all approaches
- [ ] Measure performance vs. Step 4

### Step 6: Dynamic Shader Generation (Week 4+)
- [ ] Generate GLSL from D code (like mvpgrad does)
- [ ] Support variable network architectures
- [ ] Hot-reload updated MLP weights
- [ ] Support training new architectures live

---

## Expected Performance Gains

**Current:**
- ~3-10 FPS (training + rendering)
- CPU↔GPU bottleneck

**After Step 1 (Async Training):**
- ~30-60 FPS rendering (uncapped)
- Training continues in background

**After Step 4 (GPU Pipeline):**
- ~100+ FPS at 1080p
- All work on GPU, zero transfers

**After Step 5 (Inline):**
- ~200+ FPS at 1080p (estimate)
- Single shader dispatch
- Cache-optimal access patterns

---

## Technical Notes

### GLSL MLP Forward Pass Example

```glsl
// Positional encoding (inline)
vec3 pos = hitPosition;
float encoded[36];  // 3 dims × 2 (sin/cos) × 6 levels

int idx = 0;
for (int dim = 0; dim < 3; dim++) {
    float coord = pos[dim];
    for (int level = 0; level < 6; level++) {
        float freq = float(1 << level) * 3.14159;
        encoded[idx++] = sin(freq * coord);
        encoded[idx++] = cos(freq * coord);
    }
}

// Layer 1: 36 → 128
float h1[128];
for (int i = 0; i < 128; i++) {
    float sum = b1[i];
    for (int j = 0; j < 36; j++) {
        sum += encoded[j] * w1[j * 128 + i];
    }
    h1[i] = max(0.0, sum);  // ReLU
}

// Layer 2: 128 → 128
float h2[128];
for (int i = 0; i < 128; i++) {
    float sum = b2[i];
    for (int j = 0; j < 128; j++) {
        sum += h1[j] * w2[j * 128 + i];
    }
    h2[i] = max(0.0, sum);  // ReLU
}

// ... layers 3, 4 ...

// Output: sigmoid activation
vec3 rgb;
rgb.r = 1.0 / (1.0 + exp(-output[0]));
rgb.g = 1.0 / (1.0 + exp(-output[1]));
rgb.b = 1.0 / (1.0 + exp(-output[2]));
```

### Weight Storage

**Option A: Uniforms** (simple but limited)
```glsl
uniform float w1[36 * 128];  // May exceed limit
```

**Option B: SSBO** (recommended)
```glsl
layout(std430, binding = 0) buffer Weights {
    float w1[36 * 128];
    float b1[128];
    float w2[128 * 128];
    // ... etc
};
```

### Shader Dispatch Patterns

**Compute shader (one thread per pixel):**
```glsl
layout(local_size_x = 16, local_size_y = 16) in;

void main() {
    ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
    if (pixel.x >= width || pixel.y >= height) return;
    
    // Raymarch from camera through pixel
    vec3 hitPos = raymarch(camera, pixel);
    
    // Evaluate MLP
    vec3 color = mlp_forward(hitPos);
    
    // Write to framebuffer
    imageStore(outputImage, pixel, vec4(color, 1.0));
}
```

**Dispatch:**
```d
glDispatchCompute((width + 15) / 16, (height + 15) / 16, 1);
```

---

## Open Questions

1. **Weight updates during rendering:** How to update GPU weights while shader is running?
   - Option A: Double-buffer weights, swap between frames
   - Option B: Use atomic operations (slow)
   - Option C: Only update between frames (safest)

2. **Shader compilation time:** Large shaders take time to compile
   - Solution: Cache compiled shaders
   - Generate once, hotload weights

3. **Dynamic batch size:** Training uses variable batch sizes
   - Solution: Keep training separate with own buffers
   - Rendering always uses full screen (fixed size)

4. **Debugging GPU shaders:** Harder than CPU code
   - Use RenderDoc or similar tools
   - Add debug outputs (write intermediate values to buffers)

---

## Success Metrics

- **Phase 1:** Rendering at >30 FPS while training runs in background
- **Phase 2A:** Zero CPU↔GPU transfers for hit positions or colors  
- **Phase 2B:** Single shader dispatch per frame, >100 FPS at 1080p
- **Overall:** Train a NeRF in real-time at interactive framerates

---

## Future Extensions

Once GPU pipeline is working:

1. **Add more geometry:** Spheres, boxes, complex SDFs
2. **Add lighting:** Normal calculation, Phong shading
3. **Add shadows:** Shadow rays from hit points
4. **Volume rendering:** Learn density fields, not just surfaces
5. **Full NeRF:** View-dependent effects (specularity, reflections)
6. **Instant-NGP style:** Hash grid encoding for massive scenes

This architecture will scale to all of these!
