# TinyGrad-D Code Cleanup Opportunities

## Overview
This document identifies opportunities to reduce code duplication and line count across the project.

---

## 1. Backend Operations - Massive Duplication (HIGH PRIORITY)

### Problem
Both `CPUBackend` and `GLBackend` have nearly identical implementations for:
- Unary operations (neg, exp, log, relu, sqrt)
- Binary operations (add, mul, sub, div, mulMask)
- Movement operations (reshape, permute, slice)

**Current:** ~800 lines duplicated between backends
**Potential savings:** ~400 lines

### Solution
Create abstract base class with shared implementations:

```d
abstract class BackendBase : Backend
{
    // Shared movement operations (identical in both backends)
    TensorView reshape(TensorView input, size_t[] newDims) { /* ... */ }
    TensorView permute(TensorView input, size_t[] axes) { /* ... */ }
    TensorView slice(TensorView input, size_t[] starts, size_t[] ends) { /* ... */ }
    
    // Template method pattern for element-wise ops
    protected abstract void dispatchElementwise(string operation, TensorView output, TensorView[] inputs);
    
    // Shared implementations using dispatchElementwise
    final void neg(TensorView output, TensorView input) {
        dispatchElementwise("-in_a.data[in_a_idx]", output, [input]);
    }
    // ... etc for all element-wise ops
}

class CPUBackend : BackendBase { /* only CPU-specific code */ }
class GLBackend : BackendBase { /* only GL-specific code */ }
```

---

## 2. Test Helpers - Repeated Patterns (MEDIUM PRIORITY)

### Problem
Tests repeat similar setup/teardown patterns:

**Current:** ~50 lines per test file for setup
**Potential savings:** ~150 lines across test files

### Solution A: Shared Test Fixtures
```d
// tests/test_fixtures.d
struct BackendFixture(string backendName)
{
    Backend backend;
    
    this() {
        static if (backendName == "CPU")
            backend = new CPUBackend();
        else static if (backendName == "GL")
            backend = new GLBackend();
    }
    
    ~this() {
        // Cleanup if needed
    }
}

// Usage in tests:
@("Test with CPU")
unittest {
    auto fixture = BackendFixture!"CPU"();
    // test code using fixture.backend
}
```

### Solution B: Template Test Generator
```d
// Generate tests for both backends automatically
mixin template BackendTests(string backendName)
{
    @("AddNode forward pass with " ~ backendName)
    unittest {
        auto backend = createBackend(backendName);
        // ... test code ...
    }
}

// In test file:
mixin BackendTests!"CPU";
mixin BackendTests!"GL";
```

---

## 3. OpNode Backward Passes - Repeated Buffer Allocation (MEDIUM PRIORITY)

### Problem
Many OpNode backward passes repeat the same buffer allocation pattern:

```d
auto tempBuffer = backend.allocate(view.totalSize() * view.elementSize);
auto temp = TensorView(tempBuffer, view.dims, view.strides, 0, view.elementSize);
// ... use temp ...
backend.free(tempBuffer);
```

**Current:** ~20 occurrences
**Potential savings:** ~60 lines

### Solution
Add helper method to Backend:

```d
interface Backend {
    // ... existing methods ...
    
    // RAII temporary buffer
    final TempBuffer allocateTemp(TensorView like) {
        return TempBuffer(this, like);
    }
}

struct TempBuffer {
    Backend backend;
    BufferID buffer;
    TensorView view;
    
    this(Backend backend, TensorView like) {
        this.backend = backend;
        this.buffer = backend.allocate(like.totalSize() * like.elementSize);
        this.view = TensorView(buffer, like.dims, like.strides, 0, like.elementSize);
    }
    
    ~this() {
        backend.free(buffer);
    }
    
    alias view this;  // Implicit conversion to TensorView
}

// Usage:
auto temp = backend.allocateTemp(gradOutput);
backend.mul(temp, gradOutput, savedData[0]);
// Automatically freed when temp goes out of scope
```

---

## 4. Shader Generation - String Building (LOW PRIORITY)

### Problem
`shadegen.d` builds strings with many concatenations.

**Current:** ~200 lines
**Potential savings:** ~50 lines (readability improvement)

### Solution
Use format strings more consistently:

```d
// Instead of:
string code = "";
code ~= "    uint idx0 = linear_idx / dim_product_0;\n";
code ~= "    uint idx1 = linear_idx % dim1;\n";

// Use:
string code = format!q{
    uint idx0 = linear_idx / dim_product_0;
    uint idx1 = linear_idx % dim1;
};
```

---

## 5. TypedBuilder Operations - Combinatorial Explosion (HIGH PRIORITY)

### Problem
TypedBuilder has 4 overloads each for `add`, `mul`, `sub` to handle all combinations of `TypedParameter` and `TypedNode`.

**Current:** ~200 lines of nearly identical code
**Potential savings:** ~150 lines

### Solution
Use template constraints and `static if`:

```d
auto add(T, Shapes...)(A, B)(A a, B b)
    if ((is(A == TypedParameter!(T, Shapes)) || is(A == TypedNode!(T, Shapes))) &&
        (is(B == TypedParameter!(T, Shapes)) || is(B == TypedNode!(T, Shapes))))
{
    auto node = new AddNode();
    
    static if (is(A == TypedParameter!(T, Shapes)))
        node.inputs ~= a.node;
    else
        node.inputs ~= a.node;
    
    static if (is(B == TypedParameter!(T, Shapes)))
        node.inputs ~= b.node;
    else
        node.inputs ~= b.node;
    
    static if (is(A == TypedParameter!(T, Shapes)))
        return TypedNode!(T, Shapes)(node, a.dims);
    else
        return TypedNode!(T, Shapes)(node, a.dims);
}
```

Or even simpler with a helper:

```d
private OpNode getNode(T)(T value) {
    static if (is(T == TypedParameter!U, U...))
        return value.node;
    else static if (is(T == TypedNode!U, U...))
        return value.node;
}

auto add(T, Shapes...)(A, B)(A a, B b) {
    auto node = new AddNode();
    node.inputs = [getNode(a), getNode(b)];
    return TypedNode!(T, Shapes)(node, a.dims);
}
```

---

## 6. Test Data Upload - Repeated Patterns (LOW PRIORITY)

### Problem
Tests repeatedly create buffers and upload data:

```d
auto aBuffer = backend.allocate(3 * float.sizeof);
auto aView = TensorView(aBuffer, [3UL].idup, [1UL].idup, 0, float.sizeof);
backend.uploadFloats(aBuffer, [1.0f, 2.0f, 3.0f]);
```

**Current:** ~100 occurrences
**Potential savings:** ~200 lines

### Solution
Add helper to Backend or test utilities:

```d
TensorView createAndUpload(Backend backend, size_t[] dims, float[] data) {
    size_t totalSize = 1;
    foreach (d; dims) totalSize *= d;
    assert(data.length == totalSize);
    
    auto buffer = backend.allocate(totalSize * float.sizeof);
    
    size_t[] strides = new size_t[dims.length];
    if (dims.length > 0) {
        strides[$-1] = 1;
        foreach_reverse (i; 0 .. dims.length - 1)
            strides[i] = strides[i+1] * dims[i+1];
    }
    
    auto view = TensorView(buffer, dims.idup, strides.idup, 0, float.sizeof);
    backend.uploadFloats(buffer, data);
    return view;
}
```

---

## 7. Documentation - Redundant Comments (LOW PRIORITY)

### Problem
Many files have redundant header comments that repeat information.

**Current:** ~500 lines of comments
**Potential savings:** ~200 lines

### Solution
- Remove redundant "what this file does" comments (filename is self-documenting)
- Keep only non-obvious architectural decisions
- Move detailed docs to separate ARCHITECTURE.md

---

## Summary of Potential Savings

| Category | Current Lines | After Cleanup | Savings |
|----------|---------------|---------------|---------|
| Backend duplication | ~1600 | ~1000 | ~600 |
| TypedBuilder overloads | ~200 | ~50 | ~150 |
| Test setup patterns | ~300 | ~150 | ~150 |
| OpNode buffer allocation | ~120 | ~60 | ~60 |
| Test data upload | ~300 | ~100 | ~200 |
| Documentation | ~500 | ~300 | ~200 |
| Shader generation | ~200 | ~150 | ~50 |
| **TOTAL** | **~3220** | **~1810** | **~1410** |

**Estimated total reduction: ~1400 lines (~44% reduction in affected areas)**

---

## Implementation Priority

1. **HIGH**: Backend operations refactoring (saves ~600 lines, improves maintainability)
2. **HIGH**: TypedBuilder template consolidation (saves ~150 lines, reduces complexity)
3. **MEDIUM**: OpNode buffer helpers (saves ~60 lines, improves safety with RAII)
4. **MEDIUM**: Test fixtures (saves ~150 lines, improves test consistency)
5. **LOW**: Test data helpers (saves ~200 lines, but tests are already clear)
6. **LOW**: Shader generation (saves ~50 lines, mostly readability)
7. **LOW**: Documentation cleanup (saves ~200 lines, but docs are valuable)

---

## Notes

- These changes should be made incrementally with tests passing at each step
- Some "duplication" is intentional for clarity (e.g., separate CPU/GPU backends)
- Focus on HIGH priority items first for maximum impact
- Consider creating a `common.d` module for shared utilities
