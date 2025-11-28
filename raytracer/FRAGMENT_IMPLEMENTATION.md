# Fragment Shader Implementation Plan

## Goal
Render the neural network in a single fragment shader pass at full resolution. No CPU/GPU transfers for pixel data.

## Architecture Overview

```
Coarse Pass (Compute Shader)
  ↓
  Raymarch at 64x64
  ↓
  MLP coarse forward (36 → 128 → 128 → 8)
  ↓
  Write state vectors to texture (64x64 × 8 channels)

Fine Pass (Fragment Shader) - runs per pixel
  ↓
  Sample state from texture (NEAREST NEIGHBOR - no interpolation!)
  ↓
  Compute exact positional encoding at fragment position
  ↓
  MLP fine forward inline: [state(8) + pos_enc(36)] → 32 → 3
  ↓
  Output RGB
```

## Why Nearest Neighbor?

**Critical**: The 8-channel state vector is a learned high-dimensional encoding, NOT geometric data. 
Interpolating it would be meaningless (like interpolating learned word embeddings).

Use `texture(..., GL_NEAREST)` to sample the nearest tile's state vector.

## Implementation Steps

### Step 1: Render State Vectors to Texture

Already have this working in `app.d` - the coarse pass outputs state vectors.

**TODO**: Instead of downloading to CPU, keep them in a texture:
- Allocate 64×64 RGBA32F texture (2 RGBA textures = 8 channels)
- Or single R32F texture with 8 layers (3D texture)
- Coarse MLP writes directly to this texture via image store

### Step 2: Fragment Shader Structure

```glsl
#version 430

// Inputs
in vec2 TexCoord;  // Screen UV coordinates (0-1)
out vec4 FragColor;

// State texture from coarse pass
uniform sampler2D stateTexture;  // 64x64, 8 channels (2 RGBA32F textures)

// MLP weights (fine stage only - uploaded as uniforms or SSBO)
uniform float fine_w1[44 * 32];  // (44 inputs, 32 hidden)
uniform float fine_b1[32];
uniform float fine_w2[32 * 3];   // (32 hidden, 3 outputs)
uniform float fine_b2[3];

// Camera parameters
uniform vec3 cameraPos;
uniform vec3 cameraForward;
uniform vec3 cameraRight;
uniform vec3 cameraUp;
uniform float fovScale;
uniform float aspectRatio;

void main() {
    // 1. Sample state vector (NEAREST - no interpolation!)
    vec4 state01 = texture(stateTexture, TexCoord);  // channels 0-3
    vec4 state23 = texture(stateTexture2, TexCoord); // channels 4-7
    float state[8] = float[8](
        state01.r, state01.g, state01.b, state01.a,
        state23.r, state23.g, state23.b, state23.a
    );
    
    // 2. Raymarch at exact fragment position to get hitPos
    vec3 hitPos = raymarchFragment(TexCoord);
    
    // 3. Compute positional encoding at exact position
    float posEnc[36];
    positionalEncoding(hitPos, posEnc);
    
    // 4. Concatenate: [state(8), posEnc(36)] = 44 inputs
    float inputs[44];
    for (int i = 0; i < 8; i++) inputs[i] = state[i];
    for (int i = 0; i < 36; i++) inputs[8 + i] = posEnc[i];
    
    // 5. MLP forward pass (inline)
    vec3 rgb = mlp_fine_forward(inputs);
    
    FragColor = vec4(rgb, 1.0);
}
```

### Step 3: Positional Encoding (GLSL)

```glsl
void positionalEncoding(vec3 pos, out float encoded[36]) {
    const int L = 6;  // frequency levels
    const float PI = 3.14159265359;
    
    int idx = 0;
    
    // X coordinate
    for (int level = 0; level < L; level++) {
        float freq = float(1 << level) * PI;
        encoded[idx++] = sin(freq * pos.x);
        encoded[idx++] = cos(freq * pos.x);
    }
    
    // Y coordinate
    for (int level = 0; level < L; level++) {
        float freq = float(1 << level) * PI;
        encoded[idx++] = sin(freq * pos.y);
        encoded[idx++] = cos(freq * pos.y);
    }
    
    // Z coordinate
    for (int level = 0; level < L; level++) {
        float freq = float(1 << level) * PI;
        encoded[idx++] = sin(freq * pos.z);
        encoded[idx++] = cos(freq * pos.z);
    }
}
```

### Step 4: Read Hit Positions from CPU Ray Tracing

**IMPORTANT DESIGN DECISION:** Ray tracing is done on CPU, not in shaders!

**Why CPU ray tracing?**
- Enables sophisticated algorithms (recursive path tracing)
- Full D language features available (no shader constraints)
- Easier debugging and experimentation
- GPU focuses on what it's good at: MLP evaluation
- Direct ray-object intersection is O(1) per primitive (no iterative SDF)

See [DESIGN_DECISIONS.md](DESIGN_DECISIONS.md) for full rationale.

**Implementation:**

```glsl
// CPU uploads hit positions to texture (full resolution)
uniform sampler2D hitPosTexture;  // RGB32F (xyz position per pixel)

void main() {
    // Read hit position from CPU-raymarched texture
    vec3 hitPos = texture(hitPosTexture, TexCoord).xyz;
    
    // ... rest of shader uses hitPos ...
}
```

**CPU side:**

```d
// Trace all pixels on CPU (analytical ray-object intersection)
float[] hitPositions = new float[width * height * 3];
foreach (y; 0 .. height) {
    foreach (x; 0 .. width) {
        Vec3 hitPos = tracePixel(scene, camera, x, y);  // Direct intersection
        int idx = (y * width + x) * 3;
        hitPositions[idx + 0] = hitPos.x;
        hitPositions[idx + 1] = hitPos.y;
        hitPositions[idx + 2] = hitPos.z;
    }
}

// Upload to GPU texture
glBindTexture(GL_TEXTURE_2D, hitPosTexture);
glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB32F, width, height, 
             0, GL_RGB, GL_FLOAT, hitPositions.ptr);
```

### Step 5: Inline MLP Forward Pass

```glsl
vec3 mlp_fine_forward(float inputs[44]) {
    // Layer 1: 44 → 32
    float h1[32];
    for (int i = 0; i < 32; i++) {
        float sum = fine_b1[i];
        for (int j = 0; j < 44; j++) {
            sum += inputs[j] * fine_w1[j * 32 + i];
        }
        h1[i] = max(0.0, sum);  // ReLU
    }
    
    // Layer 2: 32 → 3
    float output[3];
    for (int i = 0; i < 3; i++) {
        float sum = fine_b2[i];
        for (int j = 0; j < 32; j++) {
            sum += h1[j] * fine_w2[j * 3 + i];
        }
        output[i] = sum;
    }
    
    // Sigmoid activation
    vec3 rgb;
    rgb.r = 1.0 / (1.0 + exp(-output[0]));
    rgb.g = 1.0 / (1.0 + exp(-output[1]));
    rgb.b = 1.0 / (1.0 + exp(-output[2]));
    
    return rgb;
}
```

## Memory Layout

### State Texture Options

**Option A: 2 RGBA32F textures (8 channels)**
- `stateTexture1`: RGBA = channels 0-3
- `stateTexture2`: RGBA = channels 4-7
- Simple, widely supported

**Option B: Single R32F 3D texture (8 layers)**
- `stateTexture`: 64×64×8
- Cleaner, but requires 3D texture support

**Recommendation**: Use Option A (2 RGBA textures) for compatibility.

### Weight Storage

MLP weights (~6KB total) can be:
1. **Uniforms** (if under limit): `uniform float fine_w1[1408];`
2. **SSBO** (if over limit):
   ```glsl
   layout(std430, binding = 0) buffer Weights {
       float fine_w1[1408];
       float fine_b1[32];
       float fine_w2[96];
       float fine_b2[3];
   };
   ```

**Recommendation**: Try uniforms first (simple), fall back to SSBO if needed.

## Data Flow

```
Training Loop (async thread):
  Sample random pixels
  ↓
  Train coarse + fine MLPs
  ↓
  Upload new weights to uniforms
  
Render Loop (main thread):
  CPU: Trace all pixels (analytical intersection) → hit positions
  ↓
  Upload hit positions to texture
  ↓
  Update camera uniforms
  ↓
  Dispatch coarse compute shader (64×64)
  ↓
  Write state vectors to texture
  ↓
  Draw fullscreen quad with fragment shader
  ↓
  Fragment shader per pixel:
    - Sample state (nearest from coarse tile)
    - Read hit position (from CPU trace texture)
    - Pos encode at exact hit position
    - MLP forward: [state, posEnc] → RGB
    - Output RGB
```

**Key insight:** CPU computes geometry (ray hits via analytical intersection), GPU computes appearance (learned colors).

## Performance Expectations

- Fragment shader runs **per pixel** (e.g., 1920×1080 = 2M invocations)
- MLP is small (44→32→3), should be fast
- Main cost: raymarching in fragment shader
  - Could optimize: pass hit distance from coarse pass, skip raymarch if far

**Target**: 60+ FPS at 1080p with simple scenes

## Implementation Status

1. ✅ Create this document
2. ✅ Write compute shader for coarse pass (reads CPU hit positions, outputs state vectors)
3. ✅ Write fragment shader with inline MLP
4. ✅ Update `app.d` to use new pipeline:
   - ✅ CPU raymarching generates hit positions
   - ✅ Upload hit positions to texture
   - ✅ Coarse compute shader reads hit positions, runs MLP
   - ✅ Fine fragment shader reads state + hit positions, runs MLP
5. 🚧 Profile and optimize (next step!)

**Current Pipeline:**
```
CPU: Raymarch (any algorithm!) → hit positions texture
  ↓
GPU Coarse: Read hit pos, run MLP → state vectors (64×64)
  ↓
GPU Fine: Read state + hit pos, run MLP → RGB (full res)
  ↓
Display
```

**Key Achievement:** Zero GPU→CPU transfers for rendering! CPU raymarching result goes straight to GPU texture, MLP runs entirely on GPU, output goes directly to screen.

## Potential Optimizations

- **BVH acceleration**: For complex scenes, use bounding volume hierarchy
- **Shader caching**: Pre-compile shaders, don't rebuild each frame
- **Weight quantization**: Use fp16 weights if precision allows
- **Parallel CPU tracing**: Use D's `std.parallelism` for ray tracing

## Comparison to Current Approach

**Current (complex)**:
1. Coarse raymarch (CPU)
2. Coarse MLP (GPU)
3. Download state vectors (GPU→CPU) ❌
4. Fine raymarch (CPU)
5. Build pos_enc (CPU, then upload to GPU) ❌
6. Concatenate on CPU ❌
7. Fine MLP (GPU)
8. Copy SSBO→PBO→Texture ❌

**New (simple)**:
1. Coarse raymarch + MLP → texture (compute shader)
2. Fragment shader: sample state + raymarch + pos_enc + MLP → RGB

**No CPU/GPU transfers except weights!**
