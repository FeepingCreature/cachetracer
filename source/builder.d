/**
 * TypedBuilder - Compile-time type-safe graph builder.
 * 
 * This is the main user-facing API for building computation graphs.
 * 
 * KEY CONCEPTS:
 * - TypedParameter/TypedNode: Typed wrappers around OpNodes
 *   - Carry compile-time type information (T, Shapes...)
 *   - Build OpGraph structure
 *   - Enable compile-time shape checking
 * 
 * - Pure functional API
 *   - Operations return new nodes (not tensors)
 *   - Graph is built, not executed
 *   - Use Evaluator to execute the graph
 * 
 * USAGE:
 *   auto builder = TypedBuilder(backend);
 *   auto x = builder.parameter!(float, value(10))([10]);
 *   auto y = builder.parameter!(float, value(10))([10]);
 *   auto z = builder.add(x, y);  // Returns TypedNode
 *   
 *   auto evaluator = new Evaluator(backend, z.node);
 *   auto result = evaluator.materialize();  // Execute graph
 */
module builder;

import backend;
import opgraph;
import symbolic;
import std.conv : to;
import std.meta;

enum isValue(alias v) = is(typeof(v) == Value);

/**
 * Typed parameter wrapper.
 * Wraps a ParameterNode with compile-time type information.
 */
struct TypedParameter(T, Shapes...)
if (allSatisfy!(isValue, Shapes))
{
    import std.format : format;

    alias ElementType = T;
    alias ShapeTypes = AliasSeq!Shapes;
    enum size_t rank = Shapes.length;
    static enum string ToString(alias a) = a.toString;
    enum string shape = format!"<%-(%s, %)>"([staticMap!(ToString, ShapeTypes)]);

    ParameterNode node;

    /**
     * Get runtime dimensions.
     */
    size_t[Shapes.length] dims() const
    {
        size_t[Shapes.length] result;
        static foreach (i, Shape; Shapes) result[i] = node.data.dims[i];
        return result;
    }
}

/**
 * Typed intermediate node wrapper.
 * Wraps an OpNode with compile-time type information.
 */
struct TypedNode(T, Shapes...)
if (allSatisfy!(isValue, Shapes))
{
    alias ElementType = T;
    alias ShapeTypes = AliasSeq!Shapes;
    enum size_t rank = Shapes.length;
    
    OpNode node;
    size_t[Shapes.length] runtimeDims;  // Store dims for shape inference
    
    /**
     * Get runtime dimensions.
     */
    size_t[Shapes.length] dims() const
    {
        return runtimeDims;
    }
}

/**
 * TypedBuilder - Type-safe computation graph builder.
 * 
 * Usage:
 *   auto builder = TypedBuilder(backend);
 *   auto x = builder.parameter!(float, value(10))([10]);
 *   auto y = builder.parameter!(float, value(10))([10]);
 *   auto z = builder.add(x, y);  // Builds graph
 *   
 *   auto evaluator = new Evaluator(backend, z.node);
 *   auto result = evaluator.materialize();  // Executes graph
 */
struct TypedBuilder
{
    Backend backend;
    
    this(Backend backend)
    {
        this.backend = backend;
    }
    
    /**
     * Create a parameter node (trainable or input data).
     * Returns a typed parameter wrapper.
     */
    TypedParameter!(T, Shapes) parameter(T, Shapes...)(
        size_t[Shapes.length] runtimeDims,
        bool requiresGrad = true)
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
        
        // Allocate data and gradient buffers
        auto dataBuffer = backend.allocate(totalElements * T.sizeof);
        auto gradBuffer = backend.allocate(totalElements * T.sizeof);
        
        // Calculate strides
        size_t[] strides = new size_t[Shapes.length];
        if (Shapes.length > 0)
        {
            strides[$ - 1] = 1;
            foreach_reverse (i; 0 .. Shapes.length - 1)
                strides[i] = strides[i + 1] * runtimeDims[i + 1];
        }
        
        // Create views
        auto dataView = TensorView(
            dataBuffer,
            runtimeDims.idup,
            strides.idup,
            0,
            T.sizeof
        );
        auto gradView = TensorView(
            gradBuffer,
            runtimeDims.idup,
            strides.idup,
            0,
            T.sizeof
        );
        
        // Zero gradient
        backend.zero(gradView);
        
        // Create parameter node
        auto node = new ParameterNode(dataView, gradView, requiresGrad);
        
        return TypedParameter!(T, Shapes)(node);
    }
    
    /**
     * Upload data to a parameter.
     */
    void upload(T, Shapes...)(TypedParameter!(T, Shapes) param, const T[] data)
    {
        assert(data.length == param.node.data.totalSize());
        backend.upload(param.node.data.buffer, cast(const ubyte[])data);
    }
    
    /**
     * Download data from a parameter.
     */
    T[] download(T, Shapes...)(TypedParameter!(T, Shapes) param)
    {
        auto bytes = backend.download(param.node.data.buffer, param.node.data.totalSize() * T.sizeof);
        return cast(T[])bytes;
    }
    
    // Binary operations - build graph nodes
    
    auto add(T, Shapes...)(
        TypedParameter!(T, Shapes) a,
        TypedParameter!(T, Shapes) b)
    {
        auto node = new AddNode();
        node.inputs = [a.node, b.node];
        return TypedNode!(T, Shapes)(node, a.dims);
    }
    
    auto add(T, Shapes...)(
        TypedNode!(T, Shapes) a,
        TypedParameter!(T, Shapes) b)
    {
        auto node = new AddNode();
        node.inputs = [a.node, b.node];
        return TypedNode!(T, Shapes)(node, a.dims);
    }
    
    auto add(T, Shapes...)(
        TypedParameter!(T, Shapes) a,
        TypedNode!(T, Shapes) b)
    {
        auto node = new AddNode();
        node.inputs = [a.node, b.node];
        return TypedNode!(T, Shapes)(node, a.dims);
    }
    
    auto add(T, Shapes...)(
        TypedNode!(T, Shapes) a,
        TypedNode!(T, Shapes) b)
    {
        auto node = new AddNode();
        node.inputs = [a.node, b.node];
        return TypedNode!(T, Shapes)(node, a.dims);
    }
    
    auto mul(T, Shapes...)(
        TypedParameter!(T, Shapes) a,
        TypedParameter!(T, Shapes) b)
    {
        auto node = new MulNode();
        node.inputs = [a.node, b.node];
        return TypedNode!(T, Shapes)(node, a.dims);
    }
    
    auto mul(T, Shapes...)(
        TypedNode!(T, Shapes) a,
        TypedNode!(T, Shapes) b)
    {
        auto node = new MulNode();
        node.inputs = [a.node, b.node];
        return TypedNode!(T, Shapes)(node, a.dims);
    }
    
    auto mul(T, Shapes...)(
        TypedNode!(T, Shapes) a,
        TypedParameter!(T, Shapes) b)
    {
        auto node = new MulNode();
        node.inputs = [a.node, b.node];
        return TypedNode!(T, Shapes)(node, a.dims);
    }
    
    auto mul(T, Shapes...)(
        TypedParameter!(T, Shapes) a,
        TypedNode!(T, Shapes) b)
    {
        auto node = new MulNode();
        node.inputs = [a.node, b.node];
        return TypedNode!(T, Shapes)(node, a.dims);
    }
    
    auto sub(T, Shapes...)(
        TypedNode!(T, Shapes) a,
        TypedParameter!(T, Shapes) b)
    {
        auto node = new SubNode();
        node.inputs = [a.node, b.node];
        return TypedNode!(T, Shapes)(node, a.dims);
    }
    
    auto sub(T, Shapes...)(
        TypedNode!(T, Shapes) a,
        TypedNode!(T, Shapes) b)
    {
        auto node = new SubNode();
        node.inputs = [a.node, b.node];
        return TypedNode!(T, Shapes)(node, a.dims);
    }
    
    // Unary operations - build graph nodes
    
    auto relu(T, Shapes...)(TypedNode!(T, Shapes) input)
    {
        auto node = new ReluNode();
        node.inputs = [input.node];
        return TypedNode!(T, Shapes)(node, input.dims);
    }
    
    auto neg(T, Shapes...)(TypedNode!(T, Shapes) input)
    {
        auto node = new NegNode();
        node.inputs = [input.node];
        return TypedNode!(T, Shapes)(node, input.dims);
    }
    
    // Matrix multiplication - build graph node
    // For now, simplified to 2D only
    auto matmul(T, Value M, Value K, Value N)(
        TypedParameter!(T, M, K) a,
        TypedParameter!(T, K, N) b)
    {
        auto node = new MatMulNode();
        node.inputs = [a.node, b.node];
        return TypedNode!(T, M, N)(node, [a.dims[0], b.dims[1]]);
    }
    
    auto matmul(T, Value M, Value K, Value N)(
        TypedNode!(T, M, K) a,
        TypedParameter!(T, K, N) b)
    {
        auto node = new MatMulNode();
        node.inputs = [a.node, b.node];
        return TypedNode!(T, M, N)(node, [a.dims[0], b.dims[1]]);
    }
}

@("TypedBuilder parameter creation")
unittest
{
    auto backend = new CPUBackend();
    auto builder = TypedBuilder(backend);
    
    enum v10 = value(10);
    auto a = builder.parameter!(float, v10)([10]);
    assert(a.dims == [10]);
    
    // Upload and download
    builder.upload(a, [1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f]);
    auto data = builder.download(a);
    assert(data[0] == 1.0f);
    assert(data[9] == 10.0f);
}

@("TypedBuilder graph building")
unittest
{
    import evaluator : Evaluator;
    import dshould;
    
    auto backend = new CPUBackend();
    auto builder = TypedBuilder(backend);
    
    // Build graph: (a + b) * c
    enum v5 = value(5);
    auto a = builder.parameter!(float, v5)([5]);
    auto b = builder.parameter!(float, v5)([5]);
    auto c = builder.parameter!(float, v5)([5]);
    
    builder.upload(a, [1.0f, 2.0f, 3.0f, 4.0f, 5.0f]);
    builder.upload(b, [10.0f, 20.0f, 30.0f, 40.0f, 50.0f]);
    builder.upload(c, [2.0f, 2.0f, 2.0f, 2.0f, 2.0f]);
    
    auto sum = builder.add(a, b);
    auto result = builder.mul(sum, c);
    
    // Execute graph
    auto eval = new Evaluator(backend, result.node);
    auto output = eval.materialize();
    
    auto resultData = cast(float[])backend.download(output.buffer, 5 * float.sizeof);
    resultData.should.equal([22.0f, 44.0f, 66.0f, 88.0f, 110.0f]);
}

@("TypedBuilder compile-time type checking")
unittest
{
    auto backend = new CPUBackend();
    auto builder = TypedBuilder(backend);
    
    // These should compile
    enum v10 = value(10);
    auto a = builder.parameter!(float, v10)([10]);
    auto b = builder.parameter!(float, v10)([10]);
    auto c = builder.add(a, b);
    
    // These should fail at compile time (shape mismatch)
    static assert(!__traits(compiles, {
        enum v10 = value(10);
        enum v20 = value(20);
        auto builder = TypedBuilder(new CPUBackend());
        auto a = builder.parameter!(float, v10)([10]);
        auto b = builder.parameter!(float, v20)([20]);
        auto c = builder.add(a, b);  // ERROR: shapes don't match
    }));
}
