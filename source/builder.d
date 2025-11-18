/**
 * TypedBuilder - Compile-time type-safe wrapper around Backend.
 * 
 * This is the main user-facing API for tensor operations.
 * 
 * KEY CONCEPTS:
 * - TensorValue!(T, Shapes...): Typed reference to a backend tensor
 *   - T: Element type (float, double, etc.)
 *   - Shapes: Compile-time shape specification using Value types
 *   - Example: TensorValue!(float, value!"batch", value!784, value!10)
 * 
 * - All operations are IN-PLACE and mutating
 *   - You allocate output buffers first
 *   - Operations write results into pre-allocated buffers
 *   - This enables gradient accumulation without extra allocations
 * 
 * - Compile-time shape checking
 *   - Shapes must match exactly (enforced by type system)
 *   - Symbolic dimensions (value!"batch") can be any runtime size
 *   - Constant dimensions (value!784) must match at runtime
 * 
 * USAGE:
 *   auto builder = TypedBuilder(new CPUBackend());
 *   auto a = builder.allocate!(float, value!10)([10]);
 *   auto b = builder.allocate!(float, value!10)([10]);
 *   auto c = builder.allocate!(float, value!10)([10]);
 *   builder.add(c, a, b);  // c = a + b (in-place)
 */
module builder;

import backend;
import symbolic;
import tensor;
import std.conv : to;
import std.meta;

/**
 * Typed tensor reference.
 * 
 * This is a lightweight wrapper around a backend TensorView
 * that carries compile-time type information.
 */
struct TensorValue(T, Shapes...)
if (allSatisfy!(isValue, Shapes))
{
    alias ElementType = T;
    alias ShapeTypes = AliasSeq!Shapes;
    enum size_t rank = Rank!Shapes;
    
    TensorView view;  // Backend view
    
    /**
     * Get runtime dimensions.
     */
    size_t[Shapes.length] dims() const
    {
        size_t[Shapes.length] result;
        static foreach (i, Shape; Shapes) result[i] = view.dims[i];
        return result;
    }
    
    /**
     * Get strides.
     */
    immutable(size_t)[] strides() const
    {
        return view.strides;
    }
}

/**
 * TypedBuilder - Type-safe tensor operation builder.
 * 
 * Usage:
 *   auto builder = TypedBuilder(new CPUBackend());
 *   auto a = builder.allocate!(float, value!10)([10]);
 *   auto b = builder.allocate!(float, value!10)([10]);
 *   auto c = builder.allocate!(float, value!10)([10]);
 *   builder.add(c, a, b);  // c = a + b (in-place)
 */
struct TypedBuilder
{
    Backend backend;
    
    this(Backend backend)
    {
        this.backend = backend;
    }
    
    /**
     * Allocate a new tensor.
     * Returns a typed tensor reference.
     */
    TensorValue!(T, Shapes) allocate(T, Shapes...)(size_t[Shapes.length] runtimeDims...)
    {
        // Validate constant dimensions
        static foreach (i, Shape; Shapes)
        {
            static if (Shape.variables.length == 0)
            {
                assert(runtimeDims[i] == Shape.coefficient,
                    "Runtime dimension " ~ i.stringof ~ " = " ~ runtimeDims[i].to!string ~
                    " does not match compile-time constant " ~ Shape.coefficient.stringof);
            }
        }
        
        // Calculate total size
        size_t totalElements = 1;
        foreach (dim; runtimeDims)
            totalElements *= dim;
        
        // Allocate buffer
        auto bufferID = backend.allocate(totalElements * T.sizeof);
        
        // Calculate strides
        size_t[] strides = new size_t[Shapes.length];
        if (Shapes.length > 0)
        {
            strides[$ - 1] = 1;
            foreach_reverse (i; 0 .. Shapes.length - 1)
                strides[i] = strides[i + 1] * runtimeDims[i + 1];
        }
        
        // Create view
        auto view = TensorView(
            bufferID,
            runtimeDims.idup,
            strides.idup,
            0,
            T.sizeof
        );
        
        return TensorValue!(T, Shapes)(view);
    }
    
    /**
     * Free a tensor's buffer.
     */
    void free(T, Shapes...)(TensorValue!(T, Shapes) tensor)
    {
        backend.free(tensor.view.buffer);
    }
    
    /**
     * Fill tensor with zeros (in-place).
     */
    void zero(T, Shapes...)(TensorValue!(T, Shapes) tensor)
    {
        backend.zero(tensor.view);
    }
    
    /**
     * Copy tensor (in-place write to dst).
     */
    void copy(T, Shapes...)(
        TensorValue!(T, Shapes) dst,
        TensorValue!(T, Shapes) src)
    {
        backend.copy(dst.view, src.view);
    }
    
    // Unary operations (pure - allocate and return new tensor)
    
    auto neg(T, Shapes...)(TensorValue!(T, Shapes) input)
    {
        auto output = allocate!(T, Shapes)(input.dims);
        backend.neg(output.view, input.view);
        return output;
    }
    
    auto exp(T, Shapes...)(TensorValue!(T, Shapes) input)
    {
        auto output = allocate!(T, Shapes)(input.dims);
        backend.exp(output.view, input.view);
        return output;
    }
    
    auto log(T, Shapes...)(TensorValue!(T, Shapes) input)
    {
        auto output = allocate!(T, Shapes)(input.dims);
        backend.log(output.view, input.view);
        return output;
    }
    
    auto relu(T, Shapes...)(TensorValue!(T, Shapes) input)
    {
        auto output = allocate!(T, Shapes)(input.dims);
        backend.relu(output.view, input.view);
        return output;
    }
    
    auto sqrt(T, Shapes...)(TensorValue!(T, Shapes) input)
    {
        auto output = allocate!(T, Shapes)(input.dims);
        backend.sqrt(output.view, input.view);
        return output;
    }
    
    // Matrix multiplication (pure - allocate and return new tensor)
    auto matmul(T, B, M, K, N)(
        TensorValue!(T, B, M) a,
        TensorValue!(T, K, N) b)
    {
        // Infer output shape: (B, M) @ (K, N) -> (B, N)
        // Note: This is simplified - real matmul needs proper shape inference
        static assert(is(M == K), "Inner dimensions must match for matmul");
        auto output = allocate!(T, B, N)([a.dims[0], b.dims[1]]);
        backend.matmul(output.view, a.view, b.view);
        return output;
    }
    
    // Binary operations (pure - allocate and return new tensor)
    
    auto add(T, Shapes...)(
        TensorValue!(T, Shapes) a,
        TensorValue!(T, Shapes) b)
    {
        auto output = allocate!(T, Shapes)(a.dims);
        backend.add(output.view, a.view, b.view);
        return output;
    }
    
    auto mul(T, Shapes...)(
        TensorValue!(T, Shapes) a,
        TensorValue!(T, Shapes) b)
    {
        auto output = allocate!(T, Shapes)(a.dims);
        backend.mul(output.view, a.view, b.view);
        return output;
    }
    
    auto sub(T, Shapes...)(
        TensorValue!(T, Shapes) a,
        TensorValue!(T, Shapes) b)
    {
        auto output = allocate!(T, Shapes)(a.dims);
        backend.sub(output.view, a.view, b.view);
        return output;
    }
    
    auto div(T, Shapes...)(
        TensorValue!(T, Shapes) a,
        TensorValue!(T, Shapes) b)
    {
        auto output = allocate!(T, Shapes)(a.dims);
        backend.div(output.view, a.view, b.view);
        return output;
    }
    
    // Upload/download for CPU access
    
    void upload(T, Shapes...)(TensorValue!(T, Shapes) tensor, const T[] data)
    {
        assert(data.length == tensor.view.totalSize());
        backend.upload(tensor.view.buffer, cast(const ubyte[])data);
    }
    
    T[] download(T, Shapes...)(TensorValue!(T, Shapes) tensor)
    {
        auto bytes = backend.download(tensor.view.buffer, tensor.view.totalSize() * T.sizeof);
        return cast(T[])bytes;
    }
}

@("TypedBuilder allocation")
unittest
{
    auto builder = TypedBuilder(new CPUBackend());
    auto a = builder.allocate!(float, value!10)([10]);
    assert(a.dims == [10]);
    assert(a.strides == [1]);
    builder.free(a);
}

@("TypedBuilder operations")
unittest
{
    auto builder = TypedBuilder(new CPUBackend());
    auto a = builder.allocate!(float, value!5)([5]);
    auto b = builder.allocate!(float, value!5)([5]);
    
    // Upload data
    builder.upload(a, [1.0f, 2.0f, 3.0f, 4.0f, 5.0f]);
    builder.upload(b, [10.0f, 20.0f, 30.0f, 40.0f, 50.0f]);
    
    // Add (pure API - returns new tensor)
    auto c = builder.add(a, b);
    auto result = builder.download(c);
    assert(result == [11.0f, 22.0f, 33.0f, 44.0f, 55.0f]);
    
    // Multiply (pure API - returns new tensor)
    auto d = builder.mul(a, b);
    result = builder.download(d);
    assert(result == [10.0f, 40.0f, 90.0f, 160.0f, 250.0f]);
    
    builder.free(a);
    builder.free(b);
    builder.free(c);
    builder.free(d);
}

@("TypedBuilder symbolic dimensions")
unittest
{
    auto builder = TypedBuilder(new CPUBackend());
    auto a = builder.allocate!(float, value!"batch", value!10)([32, 10]);
    assert(a.dims == [32, 10]);
    assert(a.strides == [10, 1]);
    builder.free(a);
}

@("TypedBuilder compile-time type checking")
unittest
{
    auto builder = TypedBuilder(new CPUBackend());
    
    // These should compile
    auto a = builder.allocate!(float, value!10)([10]);
    auto b = builder.allocate!(float, value!10)([10]);
    auto c = builder.add(a, b);
    
    // These should fail at compile time (shape mismatch)
    static assert(!__traits(compiles, {
        auto a = builder.allocate!(float, value!10)([10]);
        auto b = builder.allocate!(float, value!20)([20]);
        auto c = builder.add(a, b);  // ERROR: shapes don't match
    }));
}
