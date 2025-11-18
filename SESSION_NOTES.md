# TinyGrad-D Development Session Notes

## Session 1 Summary (2025-11-18)

### What We Accomplished ✅

#### 1. **Symbolic Type System (Stage 0) - COMPLETE**
- ✅ Implemented `Value!(long coeff, string[] vars)` type for compile-time symbolic math
- ✅ CTFE-based canonicalization using `_canonicalize()` and `value!()` helper
- ✅ All arithmetic operations: multiplication, division with cancellation, addition/subtraction
- ✅ Compile-time error checking for invalid operations
- ✅ Full unit test coverage
- **Key insight**: Using CTFE with runtime string manipulation and `mixin` is much cleaner than pure template metaprogramming

#### 2. **Tensor Type System (Stage 1.2) - COMPLETE**
- ✅ `Tensor!(T, Shapes...)` as typed views over untyped `ubyte[]` buffers
- ✅ Compile-time shape validation using `Value` types
- ✅ Runtime dimension tracking with stride support
- ✅ Element access and linear indexing
- ✅ Multiple views on same buffer support
- **Key design**: Tensors don't own data - they're lightweight views

#### 3. **Backend Abstraction (Stage 1.4) - COMPLETE**
- ✅ `Backend` interface with untyped `TensorView` operations
- ✅ `CPUBackend` reference implementation
- ✅ `BufferID` opaque handle system
- ✅ All unary operations: neg, exp, log, relu, sqrt
- ✅ All binary operations: add, mul, sub, div
- ✅ Movement operations: reshape, permute, slice
- **Key design**: Backend is non-templated, works with runtime metadata

#### 4. **TypedBuilder Wrapper (Stage 1.4) - COMPLETE**
- ✅ `TypedBuilder` provides compile-time type safety over backend
- ✅ `TensorValue!(T, Shapes...)` typed tensor references
- ✅ All operations forward to backend after type checking
- ✅ Upload/download for CPU interop
- **Key design**: Type checking at compile time, zero runtime overhead

#### 5. **Stride Handling (Critical Bug Fix) - COMPLETE**
- ✅ Implemented `StrideIterator` for proper non-contiguous tensor iteration
- ✅ Fixed all operations to respect strides (transpose, permute, etc.)
- ✅ Integration test demonstrating mixed contiguous/non-contiguous operations
- ✅ All tests passing!
- **Key insight**: Co-iteration using ranges handles different stride patterns correctly

### Architecture Decisions Made

1. **Separation of Concerns**
   - Backend: Handles computation, memory, device operations (non-templated)
   - TypedBuilder: Handles compile-time type safety (templated)
   - Tensors: Lightweight views, no ownership

2. **In-Place Operations**
   - All operations mutate pre-allocated buffers
   - Critical for performance (no allocations in hot loops)
   - Enables gradient accumulation without extra memory

3. **Symbolic Dimensions**
   - Constants: `value!784` - validated at runtime
   - Variables: `value!"batch"` - any runtime size allowed
   - Products: `value!(4, "n")` - 4 * n

4. **CTFE Philosophy**
   - Use runtime algorithms at compile time (sort, string manipulation)
   - `mixin` for dynamic type generation
   - Much cleaner than pure template metaprogramming

### Current Project State

```
✅ Stage 0: Symbolic Type System - COMPLETE
✅ Stage 1.2: Tensor Types - COMPLETE  
✅ Stage 1.4: Backend & TypedBuilder - COMPLETE
⏳ Stage 1.1: OpenGL Setup - NOT STARTED
⏳ Stage 1.3: Shader Code Generation - NOT STARTED
⏳ Stage 2: Forward Operations (GPU) - NOT STARTED
⏳ Stage 3: Autograd - NOT STARTED
⏳ Stage 4: Neural Network Layers - NOT STARTED
```

### Test Status
- **4/4 modules passing unittests**
- Symbolic type system: ✅ All tests passing
- Tensor system: ✅ All tests passing
- Backend operations: ✅ All tests passing
- Stride handling: ✅ Integration test passing

### Files Created/Modified

**Core Implementation:**
- `source/symbolic.d` - Symbolic type system
- `source/tensor.d` - Tensor types (currently unused, superseded by backend approach)
- `source/backend.d` - Backend interface + CPUBackend
- `source/builder.d` - TypedBuilder wrapper
- `source/app.d` - Demo application

**Tests:**
- `tests/integration.d` - Integration tests

**Documentation:**
- `PLAN.md` - Overall project plan
- `PREP_PLAN.md` - Symbolic type system design
- `dub.json` - Project configuration

### Next Session Priorities

#### Immediate (Stage 1.3 - Index Calculation)
1. **Shader Code Generation**
   - Implement `generateIndexExpr()` for GLSL code generation
   - Handle multi-dimensional indexing with strides
   - Support broadcasting rules
   - Generate complete shader templates

#### Short-term (Stage 1.1 - OpenGL Setup)
2. **OpenGL Infrastructure**
   - Add `bindbc-opengl` dependency
   - Create GL context (GLFW or SDL)
   - Implement compute shader compilation
   - Test basic shader dispatch

3. **GPU Backend**
   - Implement `GLBackend : Backend`
   - OpenGL SSBO buffer management
   - Shader-based operations
   - Upload/download via GL

#### Medium-term (Stage 2 - Forward Operations)
4. **Operation Library**
   - Implement all primitive operations on GPU
   - Derived operations (sigmoid, tanh, etc.)
   - Matrix multiplication (critical!)
   - Broadcasting support

### Open Questions / Design Decisions Needed

1. **Shader Caching Strategy**
   - How to cache compiled shaders?
   - Key by operation type + shapes?
   - LRU eviction?

2. **Broadcasting**
   - How to handle shape broadcasting in type system?
   - Runtime vs compile-time checks?
   - Automatic expansion vs explicit?

3. **Matrix Multiplication**
   - Naive implementation first?
   - Tiled/blocked for cache efficiency?
   - Use existing GLSL libraries?

4. **Error Handling**
   - GL errors - exceptions or error codes?
   - Shader compilation failures?
   - Shape mismatch at runtime?

### Technical Debt / TODOs

- [x] `copy()` in CPUBackend assumes contiguous - should use StrideIterator ✅ FIXED
- [ ] Reduce operations (sum, max) not implemented yet
- [ ] Buffer pooling/reuse - OUT OF SCOPE for now, add later as optimization
- [ ] No reference counting for buffers - not needed for initial implementation
- [ ] Tensor.d file is currently unused (kept for reference)
- [ ] Consider renaming TensorValue to something clearer (TypedTensor? TensorRef?)

### Architecture Clarifications (2025-11-18)

- **Backend.materialize()**: Added to force pending operations to execute
  - CPU backend: no-op (immediate execution)
  - GPU backend: flushes pending compute shaders waiting for fusion
  
- **Shape inference**: Handled by TypedBuilder
  - TypedBuilder sees actual buffer sizes and types
  - Can guarantee correctness at compile time
  - OpNodes receive pre-allocated output buffers
  
- **Buffer pooling**: Deferred to later optimization phase
  - Not needed for correctness
  - Fits well with current architecture
  - Can be added transparently later

### Key Learnings

1. **CTFE is powerful** - Using runtime algorithms at compile time via CTFE is much cleaner than pure template metaprogramming

2. **Stride handling is critical** - Non-contiguous tensors (after transpose, etc.) require proper iteration, not linear indexing

3. **Separation of allocation and computation** - Tensors as views over untyped buffers gives maximum flexibility

4. **Type safety without runtime cost** - Compile-time shape checking with zero runtime overhead

5. **Test-driven development works** - Writing failing tests first exposed the stride handling bug immediately

### Performance Notes

- Current CPU backend is naive (no SIMD, no threading)
- StrideIterator has some overhead but correctness > speed for reference impl
- GPU backend will be the performance target
- Inlining should eliminate most abstraction overhead

### Resources for Next Session

**OpenGL Compute Shaders:**
- https://www.khronos.org/opengl/wiki/Compute_Shader
- https://antongerdelan.net/opengl/compute.html

**D OpenGL Bindings:**
- https://github.com/BindBC/bindbc-opengl
- https://github.com/BindBC/bindbc-glfw

**Shader Code Generation:**
- Look at how tinygrad generates kernels
- Consider using string mixins for shader templates

### Celebration! 🎉

We built a solid foundation:
- Compile-time type safety with symbolic dimensions
- Clean backend abstraction
- Proper stride handling for non-contiguous tensors
- All tests passing!

The architecture is clean, extensible, and ready for GPU acceleration. Great work!

---

## Next Session Checklist

- [ ] Review this document
- [ ] Decide: OpenGL setup first, or shader code generation first?
- [ ] Add `bindbc-opengl` and `bindbc-glfw` dependencies
- [ ] Create basic GL context test
- [ ] Implement first compute shader (probably `add`)
- [ ] Verify GPU results match CPU backend

---

**Session Duration**: ~2 hours  
**Commits**: 15 commits  
**Lines of Code**: ~1500 lines  
**Tests Passing**: 4/4 modules  
**Coffee Consumed**: ☕☕☕
