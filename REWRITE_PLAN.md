# TinyGrad-D Architecture Rewrite Plan

## Overview

This document describes the architectural rewrite to separate concerns cleanly between:
1. **Backend**: Mutating, untyped buffer operations
2. **OpGraph**: Passive computation graph structure
3. **Evaluator**: Active execution engine (forward/backward)
4. **TypedBuilder**: Compile-time type-safe graph construction

## Core Principles

### 1. Three-Layer Separation

```
TypedBuilder (compile-time types) 
    ↓ builds
OpGraph (passive structure)
    ↓ executed by
Evaluator (active traversal)
    ↓ uses
Backend (mutating operations)
```

### 2. Backend Philosophy

- **Mutating operations only**: All ops write to pre-allocated output buffers
- **Untyped**: Works with `TensorView` (runtime metadata)
- **Immediate semantics**: Behaves as if operations execute immediately
- **Internal optimization allowed**: Can defer/fuse operations internally, but semantically immediate

```d
interface Backend {
    BufferID allocate(size_t bytes);
    void free(BufferID buffer);
    
    // All operations mutate the output buffer
    void add(TensorView output, TensorView a, TensorView b);  // output = a + b
    void mul(TensorView output, TensorView a, TensorView b);  // output = a * b
    void zero(TensorView tensor);  // tensor = 0
    // ... etc
}
```

**Key insight**: Evaluator decides when to allocate fresh buffers vs reuse existing ones.

### 3. OpGraph Philosophy

- **Passive structure**: Just a DAG, no logic
- **No cached values**: Doesn't store forward results or gradients
- **No backward references**: Only stores forward edges (inputs)
- **Polymorphic operations**: Each op type is a subclass

```d
abstract class OpNode {
    OpNode[] inputs;  // Only forward references
    
    // Ops describe their math, receive pre-allocated buffers
    abstract TensorView forward(Backend backend, TensorView output, TensorView[] inputValues);
    abstract TensorView[] backward(Backend backend, TensorView[] gradOutputs, TensorView[] savedData);
}

class ParameterNode : OpNode {
    TensorView data;  // Persistent parameter buffer
    TensorView grad;  // Persistent gradient buffer
}

class AddNode : OpNode {
    // Just structure, minimal logic
}
```

**Key insight**: OpNodes are lightweight - they just describe operations, don't manage execution.

### 4. Evaluator Philosophy

- **Owns execution state**: Manages forward cache, gradient cache
- **Handles traversal**: Topological ordering, graph analysis
- **Manages buffer allocation**: Decides when to allocate vs reuse
- **Gradient accumulation**: Handles multiple consumers automatically

```d
class Evaluator {
    Backend backend;
    OpNode root;
    
    // Temporary state (only valid during forward/backward)
    private TensorView[OpNode] forwardCache;
    private TensorView[OpNode] gradientCache;
    
    TensorView materialize(OpNode node);
    void backward(ParameterNode[] params);
}
```

**Key insight**: All execution logic lives here - OpGraph is just data.

### 5. TypedBuilder Philosophy

- **Compile-time type safety**: Uses `Value` types for shape checking
- **Builds OpGraph**: Returns typed wrappers around OpNodes
- **No execution**: Just constructs the graph structure

```d
struct TypedBuilder {
    Backend backend;
    
    auto parameter(T, Shapes...)(size_t[] dims) {
        auto node = new ParameterNode(...);
        return TypedParameter!(T, Shapes)(node);
    }
    
    auto add(T, Shapes...)(
        TypedTensor!(T, Shapes) a,
        TypedTensor!(T, Shapes) b)
    {
        auto node = new AddNode();
        node.inputs = [a.node, b.node];
        return TypedIntermediate!(T, Shapes)(node);
    }
}
```

**Key insight**: Type checking at compile time, graph construction at runtime.

## Detailed Design

### Backend Interface

```d
struct BufferID {
    size_t id;
}

struct TensorView {
    BufferID buffer;
    immutable(size_t)[] dims;
    immutable(size_t)[] strides;
    size_t offset;
    size_t elementSize;
}

interface Backend {
    // Memory management
    BufferID allocate(size_t bytes);
    void free(BufferID buffer);
    void upload(BufferID buffer, const ubyte[] data);
    ubyte[] download(BufferID buffer, size_t bytes);
    
    // Materialization (force pending operations to execute)
    void materialize(TensorView view);
    
    // Utility operations
    void zero(TensorView tensor);
    void copy(TensorView dst, TensorView src);
    
    // Unary operations (output = op(input))
    void neg(TensorView output, TensorView input);
    void exp(TensorView output, TensorView input);
    void log(TensorView output, TensorView input);
    void relu(TensorView output, TensorView input);
    void sqrt(TensorView output, TensorView input);
    
    // Binary operations (output = op(a, b))
    void add(TensorView output, TensorView a, TensorView b);
    void mul(TensorView output, TensorView a, TensorView b);
    void sub(TensorView output, TensorView a, TensorView b);
    void div(TensorView output, TensorView a, TensorView b);
    
    // Reduce operations
    void sum(TensorView output, TensorView input, size_t axis);
    void max(TensorView output, TensorView input, size_t axis);
    
    // Movement operations (create new views)
    TensorView reshape(TensorView input, size_t[] newDims);
    TensorView permute(TensorView input, size_t[] axes);
    TensorView slice(TensorView input, size_t[] starts, size_t[] ends);
}
```

### OpGraph Structure

```d
abstract class OpNode {
    OpNode[] inputs;
    
    // Execute forward pass (mutating - writes to output)
    // output: pre-allocated buffer to write result
    // inputValues: computed values from inputs
    // Note: Does NOT call backend.materialize() - just applies ops
    abstract void forward(Backend backend, TensorView output, TensorView[] inputValues);
    
    // Compute gradients w.r.t. inputs (mutating - writes to gradInputs)
    // gradInputs: pre-allocated output buffers (one per input)
    // gradOutput: gradient w.r.t. this node's output
    // savedData: saved values from forward (inputs or output, depending on op)
    // Note: Does NOT call backend.materialize() - just applies ops
    abstract void backward(
        Backend backend,
        TensorView[] gradInputs,  // Pre-allocated output buffers
        TensorView gradOutput,
        TensorView[] savedData
    );
    
    // What to save for backward pass (pure - returns bool)
    abstract bool needsSavedInputs();
    abstract bool needsSavedOutput();
}

class ParameterNode : OpNode {
    TensorView data;  // Persistent
    TensorView grad;  // Persistent
    
    this(TensorView data, TensorView grad) {
        this.data = data;
        this.grad = grad;
        this.inputs = [];  // Leaf node
    }
    
    void forward(Backend backend, TensorView output, TensorView[] inputValues) {
        backend.copy(output, data);
    }
    
    void backward(Backend backend, TensorView[] gradInputs, TensorView gradOutput, TensorView[] savedData) {
        // Leaf node - no inputs to backprop to
        // Gradient accumulates in this.grad (handled by Evaluator)
    }
    
    bool needsSavedInputs() { return false; }
    bool needsSavedOutput() { return false; }
}

class AddNode : OpNode {
    void forward(Backend backend, TensorView output, TensorView[] inputValues) {
        backend.add(output, inputValues[0], inputValues[1]);
    }
    
    void backward(Backend backend, TensorView[] gradInputs, TensorView gradOutput, TensorView[] savedData) {
        // d/da (a + b) = 1, d/db (a + b) = 1
        backend.copy(gradInputs[0], gradOutput);
        backend.copy(gradInputs[1], gradOutput);
    }
    
    bool needsSavedInputs() { return false; }
    bool needsSavedOutput() { return false; }
}

class MulNode : OpNode {
    void forward(Backend backend, TensorView output, TensorView[] inputValues) {
        backend.mul(output, inputValues[0], inputValues[1]);
    }
    
    void backward(Backend backend, TensorView[] gradInputs, TensorView gradOutput, TensorView[] savedData) {
        // d/da (a * b) = b, d/db (a * b) = a
        // savedData = [a, b] (inputs)
        backend.mul(gradInputs[0], gradOutput, savedData[1]);  // grad_a = grad_out * b
        backend.mul(gradInputs[1], gradOutput, savedData[0]);  // grad_b = grad_out * a
    }
    
    bool needsSavedInputs() { return true; }  // Need both inputs
    bool needsSavedOutput() { return false; }
}

class ExpNode : OpNode {
    void forward(Backend backend, TensorView output, TensorView[] inputValues) {
        backend.exp(output, inputValues[0]);
    }
    
    void backward(Backend backend, TensorView[] gradInputs, TensorView gradOutput, TensorView[] savedData) {
        // d/dx exp(x) = exp(x)
        // savedData = [exp(x)] (output)
        backend.mul(gradInputs[0], gradOutput, savedData[0]);  // grad_x = grad_out * exp(x)
    }
    
    bool needsSavedInputs() { return false; }
    bool needsSavedOutput() { return true; }  // Need output exp(x)
}
```

### Evaluator Implementation

```d
class Evaluator {
    Backend backend;
    OpNode root;
    
    // Temporary caches (only valid during forward/backward)
    private TensorView[OpNode] forwardCache;
    private TensorView[OpNode] savedInputsCache;
    private TensorView[OpNode] savedOutputCache;
    private TensorView[OpNode] gradientCache;
    
    this(Backend backend, OpNode root) {
        this.backend = backend;
        this.root = root;
    }
    
    /**
     * Execute forward pass and return result.
     */
    TensorView materialize() {
        forwardCache.clear();
        savedInputsCache.clear();
        savedOutputCache.clear();
        
        auto result = evaluateForward(root);
        
        // Force materialization of the result
        backend.materialize(result);
        
        return result;
    }
    
    /**
     * Execute backward pass, accumulating gradients into parameters.
     */
    void backward() {
        gradientCache.clear();
        
        // Initialize root gradient
        auto rootOutput = forwardCache[root];
        auto rootGrad = backend.allocate(rootOutput.dims.length * float.sizeof);
        // Fill with 1.0 (or could be passed as parameter)
        backend.upload(rootGrad, [1.0f]);
        gradientCache[root] = TensorView(rootGrad, rootOutput.dims, rootOutput.strides, 0, float.sizeof);
        
        // Traverse in reverse topological order
        auto order = topologicalOrder(root);
        foreach_reverse (node; order) {
            if (cast(ParameterNode)node) continue;  // Leaf nodes
            
            auto gradOutput = gradientCache[node];
            
            // Allocate gradient buffers for inputs
            TensorView[] gradInputs = new TensorView[node.inputs.length];
            foreach (i, input; node.inputs) {
                auto inputValue = forwardCache[input];
                auto gradBuffer = backend.allocate(inputValue.totalSize() * inputValue.elementSize);
                gradInputs[i] = TensorView(gradBuffer, inputValue.dims, inputValue.strides, 0, inputValue.elementSize);
            }
            
            // Get saved data for backward
            TensorView[] savedData;
            if (node.needsSavedInputs()) {
                savedData = savedInputsCache[node];
            } else if (node.needsSavedOutput()) {
                savedData = [savedOutputCache[node]];
            }
            
            // Compute gradients
            node.backward(backend, gradInputs, gradOutput, savedData);
            
            // Accumulate into input gradients
            foreach (i, input; node.inputs) {
                if (auto param = cast(ParameterNode)input) {
                    // Accumulate into parameter's persistent gradient buffer
                    if (param.grad.buffer.id == 0) {
                        // First gradient - just copy
                        backend.copy(param.grad, gradInputs[i]);
                    } else {
                        // Accumulate
                        auto temp = backend.allocate(param.grad.totalSize() * param.grad.elementSize);
                        auto tempView = TensorView(temp, param.grad.dims, param.grad.strides, 0, param.grad.elementSize);
                        backend.add(tempView, param.grad, gradInputs[i]);
                        backend.copy(param.grad, tempView);
                        backend.free(temp);
                    }
                } else {
                    // Intermediate node - accumulate in cache
                    if (input in gradientCache) {
                        // Already has gradient - accumulate
                        auto temp = backend.allocate(gradInputs[i].totalSize() * gradInputs[i].elementSize);
                        auto tempView = TensorView(temp, gradInputs[i].dims, gradInputs[i].strides, 0, gradInputs[i].elementSize);
                        backend.add(tempView, gradientCache[input], gradInputs[i]);
                        gradientCache[input] = tempView;
                    } else {
                        // First gradient
                        gradientCache[input] = gradInputs[i];
                    }
                }
            }
        }
    }
    
    private TensorView evaluateForward(OpNode node) {
        // Check cache
        if (node in forwardCache)
            return forwardCache[node];
        
        TensorView result;
        
        if (auto param = cast(ParameterNode)node) {
            // Parameter - just return its data
            result = param.data;
        } else {
            // Evaluate inputs first
            TensorView[] inputValues = new TensorView[node.inputs.length];
            foreach (i, input; node.inputs) {
                inputValues[i] = evaluateForward(input);
            }
            
            // Allocate output buffer
            // Shape inference is handled by TypedBuilder at graph construction time
            // OpNode receives pre-allocated output buffer with correct shape
            auto outputBuffer = backend.allocate(inputValues[0].totalSize() * inputValues[0].elementSize);
            result = TensorView(outputBuffer, inputValues[0].dims, inputValues[0].strides, 0, inputValues[0].elementSize);
            
            // Execute operation
            node.forward(backend, result, inputValues);
            
            // Save data for backward if needed
            if (node.needsSavedInputs()) {
                savedInputsCache[node] = inputValues;
            }
            if (node.needsSavedOutput()) {
                savedOutputCache[node] = result;
            }
        }
        
        forwardCache[node] = result;
        return result;
    }
    
    private static OpNode[] topologicalOrder(OpNode root) {
        OpNode[] result;
        bool[OpNode] visited;
        
        void visit(OpNode node) {
            if (node in visited) return;
            visited[node] = true;
            
            foreach (input; node.inputs)
                visit(input);
            
            result ~= node;
        }
        
        visit(root);
        return result;
    }
}
```

### TypedBuilder Interface

```d
// Typed wrappers around OpNodes
struct TypedParameter(T, Shapes...) {
    ParameterNode node;
    alias node this;  // Implicit conversion
}

struct TypedIntermediate(T, Shapes...) {
    OpNode node;
    alias node this;
}

struct TypedBuilder {
    Backend backend;
    
    auto parameter(T, Shapes...)(size_t[] dims) {
        // Validate constant dimensions
        static foreach (i, Shape; Shapes) {
            static if (Shape.variables.length == 0) {
                assert(dims[i] == Shape.coefficient);
            }
        }
        
        // Allocate buffers
        size_t totalElements = 1;
        foreach (dim; dims) totalElements *= dim;
        
        auto dataBuffer = backend.allocate(totalElements * T.sizeof);
        auto gradBuffer = backend.allocate(totalElements * T.sizeof);
        
        // Calculate strides
        size_t[] strides = new size_t[dims.length];
        if (dims.length > 0) {
            strides[$ - 1] = 1;
            foreach_reverse (i; 0 .. dims.length - 1)
                strides[i] = strides[i + 1] * dims[i + 1];
        }
        
        auto dataView = TensorView(dataBuffer, dims.idup, strides.idup, 0, T.sizeof);
        auto gradView = TensorView(gradBuffer, dims.idup, strides.idup, 0, T.sizeof);
        
        backend.zero(gradView);
        
        auto node = new ParameterNode(dataView, gradView);
        return TypedParameter!(T, Shapes)(node);
    }
    
    auto add(T, Shapes...)(
        TypedIntermediate!(T, Shapes) a,
        TypedIntermediate!(T, Shapes) b)
    {
        auto node = new AddNode();
        node.inputs = [a.node, b.node];
        return TypedIntermediate!(T, Shapes)(node);
    }
    
    auto add(T, Shapes...)(
        TypedParameter!(T, Shapes) a,
        TypedParameter!(T, Shapes) b)
    {
        auto node = new AddNode();
        node.inputs = [a.node, b.node];
        return TypedIntermediate!(T, Shapes)(node);
    }
    
    // ... similar for other operations
}
```

### Optimizer Interface

```d
interface Optimizer {
    void step(ParameterNode[] params);
}

class SGD : Optimizer {
    Backend backend;
    float learningRate;
    
    this(Backend backend, float lr) {
        this.backend = backend;
        this.learningRate = lr;
    }
    
    void step(ParameterNode[] params) {
        foreach (param; params) {
            // param.data -= learningRate * param.grad
            auto scaled = backend.allocate(param.grad.totalSize() * param.grad.elementSize);
            auto scaledView = TensorView(scaled, param.grad.dims, param.grad.strides, 0, param.grad.elementSize);
            
            // TODO: Implement scalar multiplication
            // backend.mulScalar(scaledView, param.grad, learningRate);
            
            auto temp = backend.allocate(param.data.totalSize() * param.data.elementSize);
            auto tempView = TensorView(temp, param.data.dims, param.data.strides, 0, param.data.elementSize);
            backend.sub(tempView, param.data, scaledView);
            backend.copy(param.data, tempView);
            
            backend.free(scaled);
            backend.free(temp);
            
            // Zero gradient for next iteration
            backend.zero(param.grad);
        }
    }
}
```

## Usage Example

```d
auto backend = new CPUBackend();
auto builder = TypedBuilder(backend);

// Build graph
auto x = builder.parameter!(float, value!"batch", value!784)([32, 784]);
auto w1 = builder.parameter!(float, value!784, value!128)([784, 128]);
auto b1 = builder.parameter!(float, value!128)([128]);

auto h1 = builder.add(builder.matmul(x, w1), b1);
auto a1 = builder.relu(h1);

auto w2 = builder.parameter!(float, value!128, value!10)([128, 10]);
auto b2 = builder.parameter!(float, value!10)([10]);

auto logits = builder.add(builder.matmul(a1, w2), b2);
auto loss = builder.crossEntropy(logits, targets);

// Create evaluator
auto evaluator = new Evaluator(backend, loss.node);

// Training loop
auto optimizer = new SGD(backend, 0.01);
auto params = [w1.node, b1.node, w2.node, b2.node];

foreach (epoch; 0 .. 100) {
    // Forward
    auto lossValue = evaluator.materialize();
    
    // Backward
    evaluator.backward();
    
    // Update
    optimizer.step(params);
}
```

## Implementation Order

### Phase 1: Refactor Backend ✅ COMPLETE
- [x] Keep backend interface unchanged (already mutating)
- [x] Ensure all operations write to output buffer
- [x] Add `uploadFloats` helper
- [x] Test backend in isolation

### Phase 2: Implement OpGraph ✅ COMPLETE
- [x] Create `OpNode` base class
- [x] Implement `ParameterNode`
- [x] Implement operation nodes: `AddNode`, `MulNode`, `NegNode`, `ExpNode`
- [x] Add `needsSavedInputs()` / `needsSavedOutput()` flags
- [x] Test each operation's forward/backward in isolation

### Phase 3: Implement Evaluator ✅ COMPLETE
- [x] Implement `topologicalOrder()`
- [x] Implement `evaluateForward()` with caching
- [x] Implement `backward()` with gradient accumulation
- [x] Test with simple graphs (single op, chain, diamond)
- [x] Test gradient accumulation (multiple consumers)
- [x] Fix root gradient initialization bug

### Phase 4: Add Remaining Operations (IN PROGRESS)
- [ ] Implement `SubNode`, `DivNode`
- [ ] Implement `LogNode`, `SqrtNode`
- [ ] Fix `ReluNode` backward (needs masking operation)
- [ ] Implement reduce operations (`SumNode`, `MaxNode`)
- [ ] Add numerical gradient checking utility
- [ ] Test all operations with gradient checking

### Phase 5: Refactor TypedBuilder (NEXT)
- [ ] Create typed wrapper structs
- [ ] Implement graph construction methods
- [ ] Ensure compile-time shape checking still works
- [ ] Update all operation methods

### Phase 6: Implement Optimizer (NEXT)
- [ ] Create `Optimizer` interface
- [ ] Implement `SGD`
- [ ] Test parameter updates
- [ ] Add `Adam` (optional)

### Phase 7: Integration Testing (NEXT)
- [ ] Test full training loop
- [ ] Gradient checking (numerical vs analytical)
- [ ] Train simple network (XOR, linear regression)
- [ ] Performance testing

### Phase 8: Cleanup (FUTURE)
- [ ] Remove old code
- [ ] Update documentation
- [ ] Add examples
- [ ] Benchmark against old implementation

## Migration Strategy

### Keep Old Code Working
- Don't delete `builder.d` immediately
- Create new files: `opgraph.d`, `evaluator.d`
- Implement new system alongside old
- Switch over when new system is tested

### Testing Strategy
- Unit test each component in isolation
- Integration tests for full pipeline
- Gradient checking for correctness
- Compare results with old implementation

## Success Criteria

- [ ] All operations have forward/backward implementations
- [ ] Gradient checking passes for all operations
- [ ] Can train simple MLP on XOR problem
- [ ] Performance is comparable to old implementation
- [ ] Code is cleaner and more maintainable
- [ ] Clear separation of concerns

## Open Questions

1. **Shape inference**: ✅ RESOLVED
   - TypedBuilder handles shape inference
   - It sees the actual buffer sizes and can guarantee correctness
   - OpNodes receive pre-allocated output buffers from Evaluator
   
2. **Buffer pooling**: OUT OF SCOPE
   - Start without pooling (allocate/free each time)
   - Add pooling as optimization later (fits well with architecture)
   - Not needed for initial implementation

3. **Multiple outputs**: Do we need them?
   - Start with single output only
   - Add multi-output if needed later

4. **Gradient accumulation across batches**: Support now or later?
   - Optimizer zeros gradients after step
   - Allows manual accumulation if needed

5. **Materialization**: ✅ ADDED
   - Backend.materialize(TensorView) forces pending operations to execute
   - CPU backend: no-op (immediate execution)
   - GPU backend: flushes pending compute shaders waiting for fusion

## Notes

- This is a **significant rewrite** but the architecture is much cleaner
- The separation of concerns makes each component easier to understand and test
- The Evaluator pattern is used by PyTorch, JAX, and other modern frameworks
- Buffer management is centralized, making optimization easier later
