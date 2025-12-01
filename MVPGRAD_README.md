# MVPGrad - GPU Tensor Library with Autograd

Minimal autograd framework using OpenGL compute shaders. CPU and GPU backends with compile-time shape checking.

## Quick Start

```d
import backend;
import builder;
import symbolic;
import evaluator;
import optimizer;

// Create backend (CPU or GL)
auto backend = new CPUBackend();  // or new GLBackend()
auto builder = TypedBuilder(backend);

// Define symbolic shapes
enum v4 = value(4);   // constant 4
enum v2 = value(2);   // constant 2

// Create parameters (trainable)
auto w = builder.parameter!(float, v2, v4)([2, 4], requiresGrad: true);
builder.upload(w, [0.5f, -0.3f, 0.2f, 0.4f, -0.1f, 0.6f, -0.4f, 0.3f]);

// Create input (non-trainable)
auto x = builder.parameter!(float, v4, v2)([4, 2], requiresGrad: false);
builder.upload(x, [0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f, 1.0f]);

// Build computation graph
auto h = builder.matmul(x, w);       // (4,2) @ (2,4) -> (4,4)
auto a = builder.relu(h);            // activation
auto loss = builder.mul(a, a);       // simple loss

// Execute forward pass
auto eval = new Evaluator(backend, loss.node);
eval.materialize();

// Execute backward pass
eval.backward();

// Access gradients
auto gradW = builder.download(w.node.grad);  // d(loss)/d(w)

// Update weights (or use optimizer)
auto sgd = new SGD(backend, learningRate: 0.1f);
sgd.step([w.node]);
sgd.zeroGrad([w.node]);
```

## Core Concepts

### Backends
- `CPUBackend` - Reference implementation
- `GLBackend` - GPU acceleration via OpenGL compute shaders

### Symbolic Shapes
```d
enum v10 = value(10);              // constant
enum vBatch = value("batch");      // variable
enum v4n = value(4, "n");          // 4*n product

auto a = builder.parameter!(float, v10)([10]);
auto b = builder.parameter!(float, vBatch)([32]);  // batch=32 at runtime
```

### TypedBuilder
Compile-time shape-checked tensor operations.

```d
auto builder = TypedBuilder(backend);

// Create parameter: shape [M, N], requires gradients
auto param = builder.parameter!(float, vM, vN)([M, N], requiresGrad: true);

// Upload data
builder.upload(param, myFloatArray);

// Download data or gradients
auto data = builder.download(param);
auto gradData = builder.download(param.node.grad);
```

## Operations

### Unary Operations

```d
auto y = builder.neg(x);        // -x
auto y = builder.exp(x);        // e^x
auto y = builder.log(x);        // ln(x)
auto y = builder.relu(x);       // max(0, x)
auto y = builder.sqrt(x);       // √x
auto y = builder.sin(x);        // sin(x)
auto y = builder.cos(x);        // cos(x)
auto y = builder.sigmoid(x);    // 1/(1 + e^(-x))
auto y = builder.tanh(x);       // tanh(x)
```

### Binary Operations

```d
auto z = builder.add(x, y);     // x + y
auto z = builder.mul(x, y);     // x * y (element-wise)
auto z = builder.sub(x, y);     // x - y
auto z = builder.div(x, y);     // x / y
```

All binary ops require matching shapes (checked at compile time).

### Reduce Operations

Reduce operations aggregate values along a specified axis, removing that dimension from the output shape:

```d
// Sum all values along an axis
enum v2 = value(2), v3 = value(3);
auto a = builder.parameter!(float, v2, v3)([2, 3]);  // (2, 3)

// Sum along axis 0 (rows): (2, 3) -> (3,)
auto colSums = builder.sum!0(a);  // [sum of each column]

// Sum along axis 1 (columns): (2, 3) -> (2,)
auto rowSums = builder.sum!1(a);  // [sum of each row]

// Max works the same way
auto colMaxes = builder.max!0(a);  // (2, 3) -> (3,) - max of each column
auto rowMaxes = builder.max!1(a);  // (2, 3) -> (2,) - max of each row
```

**Syntax**: `sum!axis(input)` or `max!axis(input)`
- `axis` - which dimension to reduce (compile-time constant)
- The output shape has the specified axis removed
- All other dimensions remain unchanged

**Example with concrete values**:
```d
// Input: [[1, 2, 3],
//         [4, 5, 6]]
auto a = builder.parameter!(float, v2, v3)([2, 3]);
builder.upload(a, [1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f]);

auto colSums = builder.sum!0(a);   // [5, 7, 9] - (1+4, 2+5, 3+6)
auto rowSums = builder.sum!1(a);   // [6, 15] - (1+2+3, 4+5+6)
auto colMaxes = builder.max!0(a);  // [4, 5, 6] - max of each column
auto rowMaxes = builder.max!1(a);  // [3, 6] - max of each row
```

These operations are useful for:
- Computing totals or averages
- Finding maximum values in batches
- Normalizing data
- Implementing loss functions (e.g., mean squared error)

### Broadcasting

Add a new dimension to a tensor by broadcasting:

```d
// Broadcast a bias vector across a batch
enum v4 = value(4), v3 = value(3);

auto batch = builder.parameter!(float, v4, v3)([4, 3]);  // (4, 3) - batch of 4
auto bias = builder.parameter!(float, v3)([3]);          // (3,) - bias vector

// Broadcast bias from (3,) to (4, 3) by inserting dimension at axis 0
// Note: Must provide runtime size explicitly (4 in this case)
auto bias_broadcast = builder.broadcast!(float, 0, v4)(bias, 4);  // (4, 3)

// Now shapes match - can add element-wise
auto result = builder.add(batch, bias_broadcast);  // (4, 3)
```

The broadcast operation inserts a new dimension at the specified axis and repeats the data along that dimension. This is useful for adding biases, normalizing batches, etc.

**Syntax**: `broadcast!(T, axis, NewSize)(input, runtimeSize)`
- `T` - element type (e.g., `float`)
- `axis` - where to insert the new dimension (0 = first dimension)
- `NewSize` - compile-time size of the new dimension (a `Value`)
- `input` - tensor to broadcast
- `runtimeSize` - actual size to broadcast to (must match `NewSize` if it's a constant)

**Why the runtime size parameter?**
- If `NewSize` is a constant like `value(4)`, the runtime size is validated to match
- If `NewSize` is a variable like `value!"batch"`, you provide the actual batch size
- This keeps the implementation simple and explicit - you always know what size you're broadcasting to

**Example shapes**:
- `broadcast!(float, 0, v4)(input, 4)` on `(3,)` → `(4, 3)` (insert 4 at front)
- `broadcast!(float, 1, v4)(input, 4)` on `(3,)` → `(3, 4)` (insert 4 at end)
- `broadcast!(float, 1, v4)(input, 4)` on `(2, 3)` → `(2, 4, 3)` (insert 4 in middle)
- `broadcast!(float, 0, value!"batch")(input, 32)` on `(3,)` → `(32, 3)` (variable batch size)

### Concatenation

Concatenate two tensors along a specified axis:

```d
enum v2 = value(2), v3 = value(3), v1 = value(1);

auto a = builder.parameter!(float, v2, v3)([2, 3]);  // (2, 3)
auto b = builder.parameter!(float, v2, v1)([2, 1]);  // (2, 1)

// Concatenate along axis 1 (columns): (2,3) + (2,1) -> (2,4)
auto result = builder.concat!1(a, b);  // (2, 4)

// Expected output shape: (2, 3+1) = (2, 4)
// [[a[0,0], a[0,1], a[0,2], b[0,0]],
//  [a[1,0], a[1,1], a[1,2], b[1,0]]]
```

The concatenation axis dimension is the sum of the input dimensions at that axis. All other dimensions must match at compile time.

**Syntax**: `concat!axis(a, b)`
- `axis` - which dimension to concatenate along (compile-time constant)
- `a`, `b` - tensors to concatenate (must have same rank)
- All dimensions except `axis` must match
- Output dimension at `axis` is `a.dims[axis] + b.dims[axis]`

**Example shapes**:
- `concat!0(a, b)` on `(2, 3)` + `(1, 3)` → `(3, 3)` (concatenate rows)
- `concat!1(a, b)` on `(2, 3)` + `(2, 1)` → `(2, 4)` (concatenate columns)
- `concat!2(a, b)` on `(2, 3, 4)` + `(2, 3, 2)` → `(2, 3, 6)` (concatenate along last axis)

### Matrix Operations

```d
// 2D matmul
enum v2 = value(2), v3 = value(3), v4 = value(4);
auto a = builder.parameter!(float, v2, v3)([2, 3]);  // (2,3)
auto b = builder.parameter!(float, v3, v4)([3, 4]);  // (3,4)
auto c = builder.matmul(a, b);  // (2,4) - inner dims must match!

// Batched matmul (N-D tensors, last 2 dims are matrices)
enum vBatch = value("batch");
auto a = builder.parameter!(float, vBatch, v2, v3)([8, 2, 3]);  // batch=8
auto b = builder.parameter!(float, vBatch, v3, v4)([8, 3, 4]);
auto c = builder.matmul(a, b);  // (8, 2, 4)
```

## Training Loop Example

```d
// XOR problem
auto backend = new GLBackend();
auto builder = TypedBuilder(backend);

enum v4 = value(4), v2 = value(2), v1 = value(1);

// Input data (4 samples, 2 features)
auto x = builder.parameter!(float, v4, v2)([4, 2], false);
builder.upload(x, [0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f, 1.0f]);

// Target labels (4 samples, 1 output)
auto y = builder.parameter!(float, v4, v1)([4, 1], false);
builder.upload(y, [0.0f, 1.0f, 1.0f, 0.0f]);

// Network: 2 -> 4 -> 1 with ReLU
auto w1 = builder.parameter!(float, v2, v4)([2, 4], true);
auto w2 = builder.parameter!(float, v4, v1)([4, 1], true);

// Initialize weights (small random values)
builder.upload(w1, [0.5f, -0.3f, 0.2f, 0.4f, -0.1f, 0.6f, -0.4f, 0.3f]);
builder.upload(w2, [0.3f, -0.5f, 0.4f, -0.2f]);

// Build graph: x @ w1 -> relu -> @ w2 -> MSE loss
auto h1 = builder.matmul(x, w1);           // (4,2) @ (2,4) -> (4,4)
auto a1 = builder.relu(h1);                // (4,4)
auto pred = builder.matmul(a1, w2);        // (4,4) @ (4,1) -> (4,1)
auto diff = builder.sub(pred, y);          // (4,1)
auto loss = builder.mul(diff, diff);       // MSE: (y_pred - y)^2

// Create evaluator and optimizer
auto eval = new Evaluator(backend, loss.node);
auto sgd = new SGD(backend, 0.1f);
auto params = [w1.node, w2.node];

// Training loop
foreach (epoch; 0 .. 1000) {
    // Forward pass
    auto lossView = eval.materialize();
    
    // Backward pass (computes gradients)
    eval.backward();
    
    // Update weights
    sgd.step(params);
    
    // Zero gradients for next iteration
    sgd.zeroGrad(params);
}

// Check predictions
auto h1_test = builder.matmul(x, w1);
auto a1_test = builder.relu(h1_test);
auto pred_test = builder.matmul(a1_test, w2);

auto eval_test = new Evaluator(backend, pred_test.node);
auto predView = eval_test.materialize();
auto predictions = cast(float[])backend.download(predView.buffer, 4 * float.sizeof);

// predictions ≈ [0.0, 1.0, 1.0, 0.0]
```

## Advanced: Direct Backend Usage

For low-level control, you can use the backend directly (without TypedBuilder):

```d
auto backend = new CPUBackend();

// Allocate buffers
auto buf = backend.allocate(10 * float.sizeof);

// Upload data
backend.upload(buf, cast(const ubyte[])[1.0f, 2.0f, 3.0f]);

// Create tensor views
auto view = TensorView(buf, [3UL].idup, [1UL].idup, 0, float.sizeof);

// Operations (all in-place, writing to pre-allocated output)
auto outBuf = backend.allocate(10 * float.sizeof);
auto outView = TensorView(outBuf, [3UL].idup, [1UL].idup, 0, float.sizeof);

backend.add(outView, view, view);  // outView = view + view

// Download result
auto result = backend.download(outBuf, 3 * float.sizeof);
```

### GL Backend Interop

When using `GLBackend`, you can get the underlying OpenGL buffer handle for interoperability with other OpenGL code:

```d
import glbackend;

auto backend = new GLBackend();
auto buffer = backend.allocate(1024);

// Get the OpenGL buffer handle (GLuint)
GLuint glHandle = backend.getGLHandle(buffer);

// Use with other OpenGL code
glBindBuffer(GL_SHADER_STORAGE_BUFFER, glHandle);
// ... perform GL operations ...
glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);

// MVPGrad continues to manage the buffer lifecycle
backend.free(buffer);
```

This is useful for:
- Rendering results from compute shaders
- Sharing buffers with visualization libraries
- Integrating with existing OpenGL codebases
- Direct GPU-to-GPU data transfers

**Note**: The backend still owns the buffer. Don't call `glDeleteBuffers` on the handle yourself - use `backend.free()` instead.

## Optimizers

### SGD
```d
auto sgd = new SGD(backend, learningRate: 0.01f);

// Update parameters: param -= learningRate * grad
sgd.step([param1.node, param2.node]);

// Zero gradients
sgd.zeroGrad([param1.node, param2.node]);
```

### AdamW
```d
auto adamw = new AdamW(
    backend,
    lr: 0.001f,           // learning rate (default: 0.001)
    beta1: 0.9f,          // first moment decay (default: 0.9)
    beta2: 0.999f,        // second moment decay (default: 0.999)
    eps: 1e-8f,           // numerical stability (default: 1e-8)
    weightDecay: 0.01f    // L2 regularization (default: 0.01)
);

// Update parameters using Adam with decoupled weight decay
adamw.step([param1.node, param2.node]);

// Zero gradients
adamw.zeroGrad([param1.node, param2.node]);

// Reset optimizer state (clears momentum buffers)
adamw.resetState();
```

AdamW maintains per-parameter state (first and second moment estimates) that is lazily initialized on first use. The `resetState()` method can be used to clear this state when starting fresh training.

## Backend Operations Reference

All operations write to pre-allocated output buffers (in-place).

**Unary**: `neg`, `exp`, `log`, `relu`, `sqrt`  
**Binary**: `add`, `mul`, `sub`, `div`, `mulMask`  
**Matrix**: `matmul` (supports batching)  
**Reduce**: `sum`, `max` (along axis)  
**Movement**: `reshape`, `permute`, `slice`  
**Utility**: `zero`, `copy`, `broadcast`, `maxBackward`

See `mvpgrad/source/backend.d` for the complete Backend interface.

## Testing

```bash
# Run all tests
cd mvpgrad
dub test

# Run specific test file
dub test -- -s "XOR training"
```

## Performance Notes

- GLBackend compiles shaders on first use, then caches them
- Use batched operations when possible (batched matmul is faster than loop)
- TypedBuilder validates shapes at compile time (zero runtime overhead)
- Both backends support non-contiguous tensors (transposed, sliced)

## Example: Gradient Checking

```d
import test_gradient_checking : numericalGradient;

// Verify analytical gradients match numerical gradients
auto param = builder.parameter!(float, v10)([10], true);
auto loss = builder.mul(param, param);  // simple loss

auto eval = new Evaluator(backend, loss.node);
eval.materialize();
eval.backward();

// Check each parameter element
foreach (i; 0 .. 10) {
    float numGrad = numericalGradient(backend, param.node, loss.node, i);
    float analyticGrad = gradData[i];
    assert(abs(numGrad - analyticGrad) < 1e-5);
}
```

## Template Utility (`templateutil.d`)

A generic string template processor useful for code generation, shader generation, or any structured text output. All logic lives in D callbacks rather than complex template syntax.

### Basic Syntax

```
%{callback_name content%}
```

- Looks up `callback_name` in the callback map
- Passes `content` (and the callback map) to the callback function
- Replaces the entire `%{...%}` block with the callback's return value

### Quick Example

```d
import templateutil;

auto result = "Hello %{name%}!".processTemplate([
    "name": val("World")
]);
// result == "Hello World!"
```

### Callback Functions

#### `val(value)` - Simple substitution
Returns a fixed value, ignoring any content.

```d
"x = %{v%}".processTemplate(["v": val(42)]);
// "x = 42"
```

#### `loop(varName, start, end)` - Iteration
Repeats content for each value in range, binding `varName` to current index.

```d
q{
    %{items Item %{i%}
    %}
}.processTemplate([
    "items": loop("i", 0, 3)
]);
// "Item 0\nItem 1\nItem 2\n"
```

#### `when(condition)` - Conditional
Includes content only if condition is true.

```d
"A%{cond B%}C".processTemplate(["cond": when(true)]);   // "ABC"
"A%{cond B%}C".processTemplate(["cond": when(false)]);  // "AC"
```

#### `merge(base, additions)` - Combine callbacks
Creates a new callback map by merging additions into base (additions overwrite).

```d
auto base = ["a": val(1), "b": val(2)];
auto merged = base.merge(["b": val(20), "c": val(3)]);
// merged has: a=1, b=20, c=3
```

#### `dedent(text)` - Remove indentation
Removes common leading whitespace from all lines. Useful for inline templates.

```d
auto code = dedent(q{
    line1
    line2
        indented
});
// "line1\nline2\n    indented"
```

### Advanced: Custom Callbacks

Callbacks have signature: `string delegate(string content, Callbacks callbacks)`

```d
// Custom callback that uppercases content
auto upper = (string content, Callbacks cbs) {
    import std.string : toUpper;
    return processTemplate(content, cbs).toUpper;
};

"Say %{upper hello%}".processTemplate(["upper": upper]);
// "Say HELLO"
```

### Advanced: Nested Templates

Callbacks can recursively process content with modified callback sets:

```d
// Loop that also provides "is_last" flag
auto myLoop = (string content, Callbacks cbs) {
    auto result = appender!string;
    foreach (i; 0 .. 3) {
        result ~= processTemplate(content, cbs.merge([
            "i": val(i),
            "is_last": when(i == 2)
        ]));
    }
    return result.data;
};
```

### Whitespace Handling

- Tags at line start absorb leading whitespace and trailing newline
- Inline tags don't affect surrounding whitespace

```d
// Line-owning tag (indentation preserved in output)
q{
    code
        %{loop item%{i%}%}
    more
}.processTemplate(["loop": loop("i", 0, 2)]);
// "code\n    item0\n    item1\nmore"

// Inline tag
"x%{v%}y".processTemplate(["v": val(1)]);
// "x1y"
```

### Real-World Example: Shader Generation

```d
size_t rank = 3;

auto shader = q{
    #version 430
    
    // Uniforms for each dimension
    %{for_dims uniform uint dim%{d%};
    %}
    
    void main() {
        %{if_3d // 3D-specific code
        uint z = cyclic(dim2);%}
    }
}.processTemplate([
    "for_dims": loop("d", 0, rank),
    "if_3d": when(rank == 3),
]);
```

## Architecture

```
TypedBuilder (compile-time shapes) 
    ↓ builds
OpGraph (computation graph structure)
    ↓ executed by
Evaluator (forward/backward passes)
    ↓ uses
Backend (CPU/GPU operations)
```

See `mvpgrad/PLAN.md` for detailed architecture documentation.
