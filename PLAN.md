# TinyGrad-D: OpenGL Compute Shader Autograd Framework

## Project Overview
A minimal autograd/neural network framework in D using OpenGL 4.3+ compute shaders for GPU acceleration. Inspired by tinygrad's philosophy of minimal operations and maximum simplicity.

## Core Philosophy
- **Minimal operation set**: Reduce all operations to a small set of primitives
- **Linear computation graph**: Treat computation as a sequence of buffer operations
- **CTFE/Templates**: Leverage D's compile-time features for zero-cost abstractions
- **In-place operations**: Split initialization and computation for gradient accumulation
- **Test-driven**: Every component fully unit tested

## Technology Stack
- **Language**: D (DMD/LDC)
- **GPU Backend**: OpenGL 4.3+ Compute Shaders
- **Build System**: DUB
- **Testing**: D's built-in unittest

---

## Stage 0: Symbolic Type System (PREREQUISITE) ✅ COMPLETE

**See PREP_PLAN.md for full details**

### 0.1 Compile-Time Symbolic Math ✅
**File**: `source/symbolic.d`

- [x] `struct Value(Args...)` - Symbolic value type
  - Integer literals: `Value!5`
  - String variables: `Value!"batch"`
  - Products: `Value!(4, "n", "m")`
  - Canonical form normalization
  
- [x] Arithmetic operations
  - Multiplication: `Value!2 * Value!"n"` → `Value!(2, "n")`
  - Division with cancellation: `Value!(4, "n") / Value!"n"` → `Value!4`
  - Addition (equal types only): `Value!(2, "n") + Value!(3, "n")` → `Value!(5, "n")`
  - Compile-time errors for invalid operations

- [x] Helper functions
  - `hasVariable(string var)` - Check variable presence
  - `coefficient()` - Extract integer coefficient
  - `variables()` - Get variable list
  - `toString()` - String representation

### 0.2 Testing ✅
- [x] Unit tests for all operations
- [x] Test canonical form normalization
- [x] Test compile-time error cases
- [x] Integration tests with template constraints

## Stage 1: Tensor Abstraction & Core Infrastructure

### 1.1 Project Setup ✅ COMPLETE
- [x] Initialize DUB project structure
- [x] Set up OpenGL bindings (ImportC for GL and EGL)
- [x] Create GL context (EGL headless for compute shaders)
- [x] Implement GL compute shader compilation/dispatch utilities (glshader.d)

### 1.2 Tensor Type System
**File**: `source/tensor.d`

- [x] `struct Tensor(T, Shapes...)` - Typed view over untyped buffer
  - `Shapes` is a tuple of `Value` types (from symbolic.d)
  - Example: `Tensor!(float, value!"batch", value!784, value!10)`
  - Reference to untyped `ubyte[]` buffer (no ownership)
  - Compile-time shape validation
  - Type information for element access and interpretation

- [x] Runtime shape information
  - `size_t[N] dims` - Actual runtime dimensions (for symbolic variables)
  - `size_t[N] strides` - Stride array (in elements, not bytes)
  - `size_t offset` - Offset into buffer (in elements)
  - Total size calculation
  - Contiguity checking
  - Linear indexing
  - Element access with type safety

- [x] Buffer management
  - Tensors are always views - no ownership
  - Backing buffer is untyped `ubyte[]`
  - Multiple tensors can view same buffer with different types/shapes
  - Enables future support for tensors of structs, custom types
  - Separation of allocation from computation

### 1.3 Index Calculation & Shader Code Generation ✅ COMPLETE
**File**: `source/shadegen.d`

- [x] `string generateIndexDecomposition(...)` - CTFE function for multi-dimensional indexing
  - Converts linear index to multi-dimensional indices
  - Generates GLSL code at compile time
  - Handles arbitrary rank tensors
  - Used by element-wise shader generator

- [x] `string generateStridedIndex(...)` - Stride-based index calculation
  - Handles non-contiguous tensors (transposed, sliced, etc.)
  - Generates GLSL buffer index calculation
  
- [x] `string generateElementwiseShader(...)` - Complete shader generation
  - Combines index calculation with operation logic
  - Supports arbitrary operations and stride patterns

- [ ] Broadcasting rules implementation (deferred - not needed for current ops)

### 1.4 Buffer Management ✅ COMPLETE
**File**: `source/backend.d`

- [x] Backend interface with BufferID abstraction
  - CPU: Direct `ubyte[]` allocation (CPUBackend)
  - GPU: OpenGL SSBO handles (GLBackend)
  - Allocation/deallocation (allocate/free)
  - Upload/download (CPU<->GPU)
  - No reference counting (deferred to optimization phase)

- [x] TensorView - Untyped tensor metadata
  - Buffer reference, dims, strides, offset
  - Enables multiple views on same buffer
  - Supports non-contiguous tensors

### 1.5 Testing ✅ COMPLETE
- [x] Unit tests for shape calculations
- [x] Unit tests for stride/offset indexing
- [x] Unit tests for index expression generation (shadegen.d)
- [x] Integration tests for buffer operations

---

## Stage 2: Minimal Forward Operations ✅ COMPLETE

### 2.1 Compute Shader Infrastructure ✅ COMPLETE
**Files**: `source/glshader.d`, `source/shadegen.d`, `source/glbackend.d`

- [x] `class ComputeShader` - Shader compilation/execution (glshader.d)
  - GLSL compute shader compilation with error reporting
  - Uniform/SSBO binding
  - Dispatch with work group calculation
  - Error handling via GLContext

- [x] Shader code generation - CTFE shader generation (shadegen.d)
  - Generate complete shaders from operation templates
  - Multi-dimensional index calculations
  - Stride-aware indexing for non-contiguous tensors
  - Shader caching in GLBackend

### 2.2 Core Operations (Minimal Set) ✅ COMPLETE
**Files**: `source/opgraph.d`, `source/backend.d`, `source/glbackend.d`

Implemented on both CPU and GPU backends:

#### Unary Operations ✅
- [x] **NEG**: Negate (NegNode)
- [x] **EXP**: Exponential (ExpNode)
- [x] **LOG**: Natural logarithm (LogNode)
- [x] **RELU**: max(0, x) (ReluNode)
- [x] **SQRT**: Square root (SqrtNode)

#### Binary Operations ✅
- [x] **ADD**: Element-wise addition (AddNode)
- [x] **MUL**: Element-wise multiplication (MulNode)
- [x] **SUB**: Subtraction (SubNode)
- [x] **DIV**: Division (DivNode)
- [x] **MULMASK**: Masking operation for ReLU backward

#### Reduce Operations ✅
- [x] **SUM**: Sum along axis (SumNode)
- [x] **MAX**: Max along axis (MaxNode)

#### Movement Operations ✅
- [x] **RESHAPE**: View manipulation (backend.reshape)
- [x] **PERMUTE**: Transpose/permute dimensions (backend.permute)
- [x] **SLICE**: Slicing (backend.slice, SliceNode)
- [x] **BROADCAST**: Broadcasting for reduce backward

#### Ternary Operations
- [ ] **TernaryOps.WHERE**: Conditional selection (a ? b : c)

### 2.3 Operation Implementation Pattern ✅ COMPLETE
Operations follow the OpGraph/Evaluator pattern:

```d
// In-place operation: separate allocation from computation
// Shapes are checked at compile time!
void opAdd(T, Shapes...)(
    ref Tensor!(T, Shapes) output,  // Pre-allocated output buffer
    ref Tensor!(T, Shapes) a,       // Must match output shape
    ref Tensor!(T, Shapes) b        // Must match output shape
) {
    // 1. Generate shader code at compile time
    enum shaderCode = generateBinaryOpShader!(T, Shapes, "a + b");
    
    // 2. Compile/cache shader
    auto shader = getOrCompileShader(shaderCode);
    
    // 3. Bind buffers
    shader.bind(0, output.buffer);
    shader.bind(1, a.buffer);
    shader.bind(2, b.buffer);
    
    // 4. Set uniforms (strides, offsets, runtime dims)
    shader.setUniforms(output.runtimeDims, output.strides, output.offset,
                       a.runtimeDims, a.strides, a.offset,
                       b.runtimeDims, b.strides, b.offset);
    
    // 5. Dispatch
    shader.dispatch(output.totalSize);
}

// Matrix multiply with shape checking
auto matmul(T, B, M, N, K)(
    ref Tensor!(T, B, M, N) a,
    ref Tensor!(T, B, N, K) b
) {
    // N dimensions must match - enforced by type system!
    auto output = Tensor!(T, B, M, K)(a.runtimeDims[0], 
                                       a.runtimeDims[1], 
                                       b.runtimeDims[2]);
    // ... implementation ...
    return output;
}
```

### 2.4 Derived Operations ✅ PARTIAL
Build complex ops from primitives:
- [x] SUB - native implementation (SubNode)
- [x] DIV - native implementation (DivNode)
- [x] Sigmoid - composite implementation (SigmoidNode)
- [x] Matrix multiply - native batched implementation (MatMulNode)
- [ ] Tanh = (exp(2x) - 1) / (exp(2x) + 1) - not yet implemented

### 2.5 Testing ✅ MOSTLY COMPLETE
- [x] Unit test each primitive operation (test_opgraph_nodes.d)
- [x] Test stride/offset handling (non-contiguous tensors)
- [x] Numerical accuracy tests (gradient checking in test_gradient_checking.d)
- [x] CPU vs GPU backend tests (all operations tested on both)
- [ ] Broadcasting behavior - limited testing
- [ ] Performance benchmarks - not yet implemented

---

## Stage 3: Autograd & Backward Pass ✅ COMPLETE

### 3.1 Computation Graph ✅ COMPLETE
**File**: `source/opgraph.d`

- [x] `class OpNode` - Base operation node
  - Abstract forward/backward interface
  - Input/output shape inference
  - Saved data management (needsSavedInputs/needsSavedOutput)

- [x] `class ParameterNode` - Leaf nodes with persistent gradients
  - Stores data and gradient buffers
  - requiresGrad flag for gradient tracking

- [x] All operation nodes implemented (Add, Mul, Sub, Div, Neg, Exp, Log, Sqrt, Relu, Sum, Max, Sigmoid, Slice, MatMul)

### 3.2 Gradient Tensors ✅ COMPLETE
**File**: `source/opgraph.d`

- [x] ParameterNode contains gradient buffers
  - `TensorView data` - Forward pass data
  - `TensorView grad` - Gradient accumulator
  - `bool requiresGrad` - Track gradient flag

### 3.3 Backward Pass Rules ✅ COMPLETE
**File**: `source/opgraph.d`

All operations have backward implementations:

#### Unary Ops ✅
- [x] NEG: `grad_input = -grad_output`
- [x] EXP: `grad_input = grad_output * exp(input)`
- [x] LOG: `grad_input = grad_output / input`
- [x] RELU: `grad_input = grad_output * (input > 0)`
- [x] SQRT: `grad_input = grad_output / (2 * sqrt(input))`

#### Binary Ops ✅
- [x] ADD: `grad_a = grad_out`, `grad_b = grad_out`
- [x] MUL: `grad_a = grad_out * b`, `grad_b = grad_out * a`
- [x] SUB: `grad_a = grad_out`, `grad_b = -grad_out`
- [x] DIV: Complete derivative with proper cancellation

#### Reduce Ops ✅
- [x] SUM: `grad_input = broadcast(grad_output)` (broadcast back)
- [x] MAX: `grad_input = grad_output * (input == max)` (mask via maxBackward)

#### Movement Ops ✅
- [x] SLICE: Scatter gradient back to sliced region

### 3.4 Backward Pass Execution ✅ COMPLETE
**File**: `source/evaluator.d`

- [x] `class Evaluator` - Active execution engine
  - Forward pass with caching (`materialize()`)
  - Backward pass with gradient accumulation (`backward()`)
  - Topological ordering (DFS-based)
  - Proper gradient initialization and accumulation
  - Handles parameter vs intermediate node gradients correctly

### 3.5 Forward-Backward Fusion
- Deferred - Not needed for current implementation
- OpGraph/Evaluator pattern provides clean separation

### 3.6 Weight Update Pattern
```d
// Example usage pattern with compile-time shape checking
auto w = GradTensor!(float, Value!784, Value!128)(requiresGrad: true);
auto x = GradTensor!(float, Value!"batch", Value!784)(batchSize, requiresGrad: false);

// Forward - shapes checked at compile time!
auto h = matmul(x, w);  // Type: GradTensor!(float, Value!"batch", Value!128)
auto loss = mse(h, target);

// Backward
loss.backward();

// Update (in-place)
w.data -= learningRate * w.grad;
w.grad.zero_();  // Reset gradient accumulator
```

### 3.6 Optimizer Implementation ✅ COMPLETE
**File**: `source/optimizer.d`

- [x] `interface Optimizer` - Base optimizer interface
- [x] `class SGD` - Stochastic Gradient Descent
  - Parameter updates with learning rate
  - Gradient zeroing
  - Tested and working

### 3.7 Testing ✅ COMPLETE
- [x] Gradient checking (numerical vs analytical) - test_gradient_checking.d
- [x] Test each operation's backward pass - test_opgraph_nodes.d
- [x] Test gradient accumulation - test_stress.d
- [x] Test multi-path gradients - working in XOR training
- [x] Integration test: XOR neural network training - test_xor.d ✅ **PASSING!**

---

## Stage 4: Neural Network Layers (Post-MVP)

### 4.1 Layer Abstractions
**File**: `source/nn.d`

- [ ] `interface Layer(T, size_t N)` - Base layer interface
- [ ] Linear layer
- [ ] Convolution (via im2col + matmul)
- [ ] Batch normalization
- [ ] Dropout

### 4.2 Optimizers
**File**: `source/optim.d`

- [ ] SGD
- [ ] Adam
- [ ] RMSprop

### 4.3 Loss Functions
**File**: `source/loss.d`

- [ ] MSE
- [ ] Cross-entropy
- [ ] Binary cross-entropy

---

## Project Structure

```
tinygrad-d/
├── dub.json                 # Project configuration
├── PLAN.md                  # This file
├── README.md                # User documentation
├── source/
│   ├── app.d                # Example/test application
│   ├── tensor.d             # Tensor types (Stage 1)
│   ├── indexing.d           # Index calculation (Stage 1)
│   ├── buffer.d             # GL buffer management (Stage 1)
│   ├── shader.d             # Compute shader infrastructure (Stage 2)
│   ├── ops.d                # Forward operations (Stage 2)
│   ├── graph.d              # Computation graph (Stage 3)
│   ├── autograd.d           # Gradient tensors & backward (Stage 3)
│   ├── backward.d           # Backward pass rules (Stage 3)
│   ├── fusion.d             # Forward-backward fusion (Stage 3)
│   ├── nn.d                 # Neural network layers (Stage 4)
│   ├── optim.d              # Optimizers (Stage 4)
│   └── loss.d               # Loss functions (Stage 4)
├── shaders/                 # GLSL compute shader templates
│   ├── unary.glsl
│   ├── binary.glsl
│   ├── reduce.glsl
│   └── movement.glsl
└── tests/
    ├── test_tensor.d
    ├── test_ops.d
    ├── test_autograd.d
    └── test_integration.d
```

---

## Key Design Decisions

### 1. Separation of Allocation and Computation
All operations split into:
1. **Buffer Allocation**: Create untyped `ubyte[]` buffer
2. **Tensor Creation**: Create typed view over buffer
3. **Computation**: Write to buffer through tensor view

This enables gradient accumulation without extra allocations:
```d
// Allocate buffer once
auto grad_buffer = allocBuffer(784 * 128 * float.sizeof);
auto grad_w = Tensor!(float, value!784, value!128)(grad_buffer, [784, 128]);
grad_w.zero_();

// Accumulate from multiple backward passes
foreach (batch; batches) {
    // ... forward pass ...
    backward(loss);
    // grad_w now contains accumulated gradients in grad_buffer
}
```

**Benefits**:
- Tensors are lightweight views (no ownership)
- Same buffer can be viewed with different types/shapes
- Easy to implement buffer pooling
- Supports tensors of structs and custom types
- Clear separation of memory management from computation

### 2. CTFE Shader Generation
Generate shader code at compile time:
```d
enum shaderCode = q{
    #version 430
    layout(local_size_x = 256) in;
    layout(std430, binding = 0) buffer Output { float out_data[]; };
    layout(std430, binding = 1) buffer InputA { float a_data[]; };
    layout(std430, binding = 2) buffer InputB { float b_data[]; };
    
    uniform uint offset_out, offset_a, offset_b;
    uniform uint stride0_out, stride0_a, stride0_b;
    // ... more strides ...
    
    void main() {
        uint idx = gl_GlobalInvocationID.x;
        // Generated index calculation
        %s
        out_data[out_idx] = a_data[a_idx] + b_data[b_idx];
    }
}.format(generateIndexExpr(...));
```

### 3. Minimal Operation Set
Following tinygrad, derive everything from ~15 primitives:
- Reduces code complexity
- Easier to optimize backend
- Simpler backward pass implementation
- Trade slight performance for maintainability

### 4. Linear Computation Graph
No DAG complexity:
- Operations recorded in execution order
- Backward pass = reverse iteration
- Simpler memory management
- Easier debugging

---

## Development Workflow

### Phase 1: Foundation (Stage 1)
1. Set up project, GL context
2. Implement tensor types with tests
3. Verify index calculation correctness
4. Test buffer upload/download

### Phase 2: Forward Pass (Stage 2)
1. Implement one operation (ADD) end-to-end
2. Verify shader generation works
3. Add remaining operations incrementally
4. Build derived operations
5. Performance testing

### Phase 3: Autograd (Stage 3)
1. Implement graph recording
2. Add backward for one operation (ADD)
3. Test gradient checking
4. Add remaining backward passes
5. Implement gradient accumulation
6. Test simple training loop

### Phase 4: Optimization & Features (Stage 4)
1. Add common layers
2. Implement optimizers
3. Performance optimization
4. Documentation

---

## Testing Strategy

### Unit Tests
- Every function has unittest block
- Test edge cases (empty tensors, broadcasting, etc.)
- Test numerical accuracy

### Integration Tests
- End-to-end forward pass
- End-to-end backward pass
- Simple network training (XOR, MNIST)

### Gradient Checking
```d
// Numerical gradient
auto eps = 1e-5;
x.data[i] += eps;
auto loss_plus = forward(x);
x.data[i] -= 2*eps;
auto loss_minus = forward(x);
auto numerical_grad = (loss_plus - loss_minus) / (2*eps);

// Analytical gradient
backward(loss);
auto analytical_grad = x.grad[i];

assert(abs(numerical_grad - analytical_grad) < 1e-4);
```

---

## Success Criteria

### Stage 1 Complete
- [ ] Can create tensors with arbitrary shapes/strides
- [ ] Can upload/download data to/from GPU
- [ ] Index calculation generates correct GLSL code
- [ ] All unit tests pass

### Stage 2 Complete
- [ ] All primitive operations implemented
- [ ] Can compute forward pass of simple network
- [ ] Numerical results match CPU reference
- [ ] Performance is reasonable (>100 GFLOPS on simple ops)

### Stage 3 Complete
- [ ] Can record computation graph
- [ ] Backward pass computes correct gradients
- [ ] Gradient checking passes for all operations
- [ ] Can train simple network (XOR problem)
- [ ] Can train on MNIST with >95% accuracy

### Stage 4 Complete
- [ ] Common layers implemented
- [ ] Multiple optimizers available
- [ ] Can train ResNet-like architecture
- [ ] Documentation complete

---

## Future Enhancements (Beyond Scope)

- Kernel fusion optimization
- Multi-GPU support
- Mixed precision training
- Graph optimization passes
- JIT compilation of operation sequences
- CPU fallback backend
- Vulkan compute backend
- Model serialization
- Distributed training

---

## Notes & Considerations

### Memory Management
- Use reference counting for buffers
- Implement buffer pooling for efficiency
- Consider arena allocation for temporary buffers

### Error Handling
- Validate shapes at compile time where possible
- Runtime checks for dynamic operations
- Clear error messages with operation context

### Debugging
- Add visualization of computation graph
- Implement gradient checking utilities
- Add profiling hooks for performance analysis

### Performance
- Start simple, optimize later
- Profile before optimizing
- Consider kernel fusion for common patterns
- Benchmark against PyTorch/JAX for reference

---

## Getting Started

1. Install dependencies:
   ```bash
   dub add bindbc-opengl
   dub add bindbc-glfw  # or bindbc-sdl
   ```

2. Create basic GL context test:
   ```bash
   dub run
   ```

3. Implement Stage 1, test thoroughly

4. Proceed to Stage 2

---

## Timeline Estimate

- **Stage 1**: 1-2 weeks (foundation is critical)
- **Stage 2**: 2-3 weeks (shader generation is complex)
- **Stage 3**: 2-3 weeks (autograd is tricky)
- **Stage 4**: 1-2 weeks (building on solid foundation)

**Total**: 6-10 weeks for a working prototype

---

## Conclusion

This is an ambitious but achievable project. D's compile-time features make it uniquely suited for this kind of metaprogramming-heavy framework. The key is to:

1. **Start simple**: Get one operation working end-to-end
2. **Test thoroughly**: Gradient checking catches bugs early
3. **Iterate**: Add operations incrementally
4. **Stay minimal**: Resist feature creep until core works

The tinygrad philosophy of minimal operations is perfect for a project of this scope. Good luck! 🚀
