/**
 * GLSL shader sources for two-stage neural rendering
 */
module shaders;

/**
 * Coarse compute shader: Read hit positions from CPU, run coarse MLP, write state vectors to texture
 * NOTE: CPU does ALL raymarching! This allows sophisticated algorithms (cone tracing, path tracing, etc.)
 */
immutable coarseComputeShader = q{
#version 430

layout(local_size_x = 8, local_size_y = 8) in;

// Output: 2 RGBA32F textures = 8 channels (state vector)
layout(rgba32f, binding = 0) uniform writeonly image2D stateTexture1;  // channels 0-3
layout(rgba32f, binding = 1) uniform writeonly image2D stateTexture2;  // channels 4-7

// Input: Hit positions from CPU raymarching (RGB32F = xyz position)
uniform sampler2D hitPosTexture;

// Coarse MLP weights (36 → 128 → 128 → 8)
layout(std430, binding = 0) readonly buffer CoarseW1 { float data[]; } coarse_w1;
layout(std430, binding = 1) readonly buffer CoarseB1 { float data[]; } coarse_b1;
layout(std430, binding = 2) readonly buffer CoarseW2 { float data[]; } coarse_w2;
layout(std430, binding = 3) readonly buffer CoarseB2 { float data[]; } coarse_b2;
layout(std430, binding = 4) readonly buffer CoarseW3 { float data[]; } coarse_w3;
layout(std430, binding = 5) readonly buffer CoarseB3 { float data[]; } coarse_b3;

const float PI = 3.14159265359;
const int L = 6;  // Positional encoding levels

// Positional encoding
void positionalEncoding(vec3 pos, out float encoded[36]) {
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

// Coarse MLP forward pass: 36 → 128 → 128 → 8
void coarseMLP(float posEnc[36], out float state[8]) {
    float h1[128];
    float h2[128];
    
    // Layer 1: 36 → 128
    for (int i = 0; i < 128; i++) {
        float sum = coarse_b1.data[i];
        for (int j = 0; j < 36; j++) {
            sum += posEnc[j] * coarse_w1.data[j * 128 + i];
        }
        h1[i] = max(0.0, sum);  // ReLU
    }
    
    // Layer 2: 128 → 128
    for (int i = 0; i < 128; i++) {
        float sum = coarse_b2.data[i];
        for (int j = 0; j < 128; j++) {
            sum += h1[j] * coarse_w2.data[j * 128 + i];
        }
        h2[i] = max(0.0, sum);  // ReLU
    }
    
    // Layer 3: 128 → 8 (sigmoid to bound state to [0,1] for stable fine MLP training)
    for (int i = 0; i < 8; i++) {
        float sum = coarse_b3.data[i];
        for (int j = 0; j < 128; j++) {
            sum += h2[j] * coarse_w3.data[j * 8 + i];
        }
        state[i] = 1.0 / (1.0 + exp(-sum));  // Sigmoid bounds state to [0,1]
    }
}

void main() {
    ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
    ivec2 size = imageSize(stateTexture1);
    
    if (pixel.x >= size.x || pixel.y >= size.y) return;
    
    // Convert pixel to UV (center of tile)
    vec2 uv = (vec2(pixel) + 0.5) / vec2(size);
    
    // Read hit position from CPU raymarching (nearest neighbor sampling)
    // CPU did the hard work - we just read the result!
    vec3 hitPos = texture(hitPosTexture, uv).xyz;
    
    // Positional encoding
    float posEnc[36];
    positionalEncoding(hitPos, posEnc);
    
    // Run coarse MLP
    float state[8];
    coarseMLP(posEnc, state);
    
    // Write state to textures (2 RGBA = 8 channels)
    vec4 state01 = vec4(state[0], state[1], state[2], state[3]);
    vec4 state23 = vec4(state[4], state[5], state[6], state[7]);
    
    imageStore(stateTexture1, pixel, state01);
    imageStore(stateTexture2, pixel, state23);
}
};

/**
 * Fine fragment shader: Sample state, raymarch at exact position, run fine MLP inline
 */
immutable fineFragmentShader = q{
#version 430

in vec2 TexCoord;
out vec4 FragColor;

// State textures from coarse pass
uniform sampler2D stateTexture1;  // channels 0-3
uniform sampler2D stateTexture2;  // channels 4-7

// Hit positions from CPU raymarching (RGB32F = xyz position)
uniform sampler2D hitPosTexture;

// Fine MLP weights (44 → 32 → 32 → 3)
layout(std430, binding = 6) readonly buffer FineW1 { float data[]; } fine_w1;
layout(std430, binding = 7) readonly buffer FineB1 { float data[]; } fine_b1;
layout(std430, binding = 8) readonly buffer FineW2 { float data[]; } fine_w2;
layout(std430, binding = 9) readonly buffer FineB2 { float data[]; } fine_b2;
layout(std430, binding = 10) readonly buffer FineW3 { float data[]; } fine_w3;
layout(std430, binding = 11) readonly buffer FineB3 { float data[]; } fine_b3;

// Camera uniforms (same as coarse pass)
uniform vec3 cameraPos;
uniform vec3 cameraForward;
uniform vec3 cameraRight;
uniform vec3 cameraUp;
uniform float fovScale;
uniform float aspectRatio;

const float PI = 3.14159265359;
const int L = 6;

// Positional encoding
void positionalEncoding(vec3 pos, out float encoded[36]) {
    int idx = 0;
    
    for (int level = 0; level < L; level++) {
        float freq = float(1 << level) * PI;
        encoded[idx++] = sin(freq * pos.x);
        encoded[idx++] = cos(freq * pos.x);
    }
    
    for (int level = 0; level < L; level++) {
        float freq = float(1 << level) * PI;
        encoded[idx++] = sin(freq * pos.y);
        encoded[idx++] = cos(freq * pos.y);
    }
    
    for (int level = 0; level < L; level++) {
        float freq = float(1 << level) * PI;
        encoded[idx++] = sin(freq * pos.z);
        encoded[idx++] = cos(freq * pos.z);
    }
}

// Fine MLP: [state(8) + pos_enc(36)] = 44 → 32 → 32 → 3
vec3 fineMLP(float inputs[44]) {
    float h1[32];
    float h2[32];
    
    // Layer 1: 44 → 32
    for (int i = 0; i < 32; i++) {
        float sum = fine_b1.data[i];
        for (int j = 0; j < 44; j++) {
            sum += inputs[j] * fine_w1.data[j * 32 + i];
        }
        h1[i] = max(0.0, sum);  // ReLU
    }
    
    // Layer 2: 32 → 32
    for (int i = 0; i < 32; i++) {
        float sum = fine_b2.data[i];
        for (int j = 0; j < 32; j++) {
            sum += h1[j] * fine_w2.data[j * 32 + i];
        }
        h2[i] = max(0.0, sum);  // ReLU
    }
    
    // Layer 3: 32 → 3
    float result[3];
    for (int i = 0; i < 3; i++) {
        float sum = fine_b3.data[i];
        for (int j = 0; j < 32; j++) {
            sum += h2[j] * fine_w3.data[j * 3 + i];
        }
        result[i] = sum;
    }
    
    // Sigmoid activation
    vec3 rgb;
    rgb.r = 1.0 / (1.0 + exp(-result[0]));
    rgb.g = 1.0 / (1.0 + exp(-result[1]));
    rgb.b = 1.0 / (1.0 + exp(-result[2]));
    
    return rgb;
}

void main() {
    // 1. Sample state vector (NEAREST - no interpolation!)
    vec4 state01 = texture(stateTexture1, TexCoord);
    vec4 state23 = texture(stateTexture2, TexCoord);
    
    float state[8];
    state[0] = state01.r;
    state[1] = state01.g;
    state[2] = state01.b;
    state[3] = state01.a;
    state[4] = state23.r;
    state[5] = state23.g;
    state[6] = state23.b;
    state[7] = state23.a;
    
    // 2. Read hit position from CPU-raymarched texture
    vec3 hitPos = texture(hitPosTexture, TexCoord).xyz;
    
    // 3. Positional encoding at exact position
    float posEnc[36];
    positionalEncoding(hitPos, posEnc);
    
    // 4. Concatenate: [state(8), posEnc(36)] = 44 inputs
    float inputs[44];
    for (int i = 0; i < 8; i++) inputs[i] = state[i];
    for (int i = 0; i < 36; i++) inputs[8 + i] = posEnc[i];
    
    // 5. Run fine MLP
    vec3 rgb = fineMLP(inputs);
    
    FragColor = vec4(rgb, 1.0);
}
};

/**
 * Simple vertex shader for fullscreen quad
 */
immutable fullscreenVertexShader = q{
#version 330 core
layout (location = 0) in vec2 aPos;
layout (location = 1) in vec2 aTexCoord;
out vec2 TexCoord;
void main() {
    TexCoord = aTexCoord;
    gl_Position = vec4(aPos, 0.0, 1.0);
}
};
