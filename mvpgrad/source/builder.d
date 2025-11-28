/**
 * TypedBuilder - Compile-time type-safe graph builder.
 * Typed wrappers around OpNodes with compile-time shape checking.
 */
module builder;

import backend;
import opgraph;
import symbolic;
import std.conv : to;
import std.meta;

enum isValue(alias v) = is(typeof(v) == Value);

// Helper to insert a type at a specific position in a type sequence
alias InsertAt(size_t index, alias v, Args...) = AliasSeq!(Args[0..index], v, Args[index..$]);

// Helper to remove a type at a specific position in a type sequence
alias RemoveAt(size_t index, Args...) = AliasSeq!(Args[0..index], Args[index+1..$]);

struct TypedNode(T, Shapes...)
if (allSatisfy!(isValue, Shapes))
{
    alias ShapeTypes = AliasSeq!Shapes;
    
    OpNode node;
    size_t[Shapes.length] runtimeDims;  // Store dims for shape inference
    
    size_t[Shapes.length] dims() const
    {
        return runtimeDims;
    }
}

struct TypedParameter(T, Shapes...)
if (allSatisfy!(isValue, Shapes))
{
    import std.format : format;

    alias ShapeTypes = AliasSeq!Shapes;
    static enum string ToString(alias a) = a.toString;
    enum string shape = format!"<%-(%s, %)>"([staticMap!(ToString, ShapeTypes)]);

    ParameterNode node;
    
    // TypedParameter is a superset of TypedNode - it can be used anywhere a TypedNode is expected
    TypedNode!(T, Shapes) asNode()
    {
        size_t[Shapes.length] dims;
        static foreach (i, Shape; Shapes) dims[i] = node.data.dims[i];
        return TypedNode!(T, Shapes)(node, dims);
    }
    
    alias asNode this;  // Implicit conversion to TypedNode

    size_t[Shapes.length] dims() const
    {
        size_t[Shapes.length] result;
        static foreach (i, Shape; Shapes) result[i] = node.data.dims[i];
        return result;
    }
}

struct TypedBuilder
{
    Backend backend;
    
    this(Backend backend)
    {
        this.backend = backend;
    }
    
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
    
    void upload(T, Shapes...)(TypedParameter!(T, Shapes) param, const T[] data)
    {
        assert(data.length == param.node.data.totalSize());
        backend.upload(param.node.data.buffer, cast(const ubyte[])data);
    }
    
    T[] download(T, Shapes...)(TypedParameter!(T, Shapes) param)
    {
        auto bytes = backend.download(param.node.data.buffer, param.node.data.totalSize() * T.sizeof);
        return cast(T[])bytes;
    }
    
    // Binary operations - build graph nodes
    
    auto add(T, Shapes...)(
        TypedNode!(T, Shapes) a,
        TypedNode!(T, Shapes) b)
    {
        auto node = new AddNode();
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
    
    auto sigmoid(T, Shapes...)(TypedNode!(T, Shapes) input)
    {
        auto node = new SigmoidNode();
        node.inputs = [input.node];
        return TypedNode!(T, Shapes)(node, input.dims);
    }
    
    auto sin(T, Shapes...)(TypedNode!(T, Shapes) input)
    {
        auto node = new SinNode();
        node.inputs = [input.node];
        return TypedNode!(T, Shapes)(node, input.dims);
    }
    
    auto cos(T, Shapes...)(TypedNode!(T, Shapes) input)
    {
        auto node = new CosNode();
        node.inputs = [input.node];
        return TypedNode!(T, Shapes)(node, input.dims);
    }
    
    auto tanh(T, Shapes...)(TypedNode!(T, Shapes) input)
    {
        auto node = new TanhNode();
        node.inputs = [input.node];
        return TypedNode!(T, Shapes)(node, input.dims);
    }
    
    // Reduce operations - reduce along an axis, removing that dimension
    
    auto sum(size_t axis, T, Shapes...)(TypedNode!(T, Shapes) input)
    {
        static assert(axis < Shapes.length, "Axis out of bounds");
        
        auto node = new SumNode(axis);
        node.inputs = [input.node];
        
        // Build output dimensions: remove axis dimension
        size_t[Shapes.length - 1] outputDims;
        size_t outIdx = 0;
        foreach (i; 0 .. Shapes.length)
        {
            if (i != axis)
            {
                outputDims[outIdx] = input.dims[i];
                outIdx++;
            }
        }
        
        // Build output shape type: remove axis dimension
        alias OutputShapes = RemoveAt!(axis, Shapes);
        
        return TypedNode!(T, OutputShapes)(node, outputDims);
    }
    
    auto max(size_t axis, T, Shapes...)(TypedNode!(T, Shapes) input)
    {
        static assert(axis < Shapes.length, "Axis out of bounds");
        
        auto node = new MaxNode(axis);
        node.inputs = [input.node];
        
        // Build output dimensions: remove axis dimension
        size_t[Shapes.length - 1] outputDims;
        size_t outIdx = 0;
        foreach (i; 0 .. Shapes.length)
        {
            if (i != axis)
            {
                outputDims[outIdx] = input.dims[i];
                outIdx++;
            }
        }
        
        // Build output shape type: remove axis dimension
        alias OutputShapes = RemoveAt!(axis, Shapes);
        
        return TypedNode!(T, OutputShapes)(node, outputDims);
    }
    
    // Matrix multiplication - build graph node
    // For now, simplified to 2D only
    auto matmul(T, Value M, Value K, Value N)(
        TypedNode!(T, M, K) a,
        TypedNode!(T, K, N) b)
    {
        auto node = new MatMulNode();
        node.inputs = [a.node, b.node];
        return TypedNode!(T, M, N)(node, [a.dims[0], b.dims[1]]);
    }
    
    // Broadcast - insert a new dimension with specified size
    // Example: broadcast(<Y>, axis=0, N, runtimeSize=4) -> <N, Y>
    // Note: runtimeSize must match N if N is a constant, or provide the actual size if N is a variable
    auto broadcast(T, size_t axis, Value N, Shapes...)(
        TypedNode!(T, Shapes) input,
        size_t runtimeSize)
    {
        // Validate if N is a constant
        static if (N.variables.length == 0)
        {
            assert(runtimeSize == N.coefficient,
                   "Runtime size " ~ runtimeSize.to!string ~ 
                   " does not match compile-time constant " ~ N.coefficient.to!string);
        }
        
        auto node = new BroadcastNode(axis, runtimeSize);
        node.inputs = [input.node];
        
        // Build output dimensions: insert runtimeSize at axis position
        size_t[Shapes.length + 1] outputDims;
        static foreach (i; 0 .. axis)
            outputDims[i] = input.dims[i];
        outputDims[axis] = runtimeSize;
        static foreach (i; axis .. Shapes.length)
            outputDims[i + 1] = input.dims[i];
        
        // Build output shape type: insert N at axis position
        alias OutputShapes = InsertAt!(axis, N, Shapes);
        
        return TypedNode!(T, OutputShapes)(node, outputDims);
    }
    
    // Concatenate - join two tensors along an axis
    // Example: concat(<3, 4>, <3, 1>, axis=1) -> <3, 5>
    // The concatenated dimension (SizeA + SizeB) must be provided as ConcatSize
    auto concat(size_t axis, A, B)(A a, B b)
    if (is(A: TypedNode!(T, ShapesA), T, ShapesA...)
        && is(B: TypedNode!(T, ShapesB), ShapesB...))
    {
        import std.traits : TemplateArgsOf;

        alias T = TemplateArgsOf!A[0];
        alias ShapesA = TemplateArgsOf!A[1 .. $];
        alias ShapesB = TemplateArgsOf!B[1 .. $];

        // Validate ranks match
        static assert(ShapesA.length == ShapesB.length, "Inputs must have same rank");
        static assert(axis < ShapesA.length, "Axis out of bounds");
        
        // Validate non-concat dimensions match at compile time
        static foreach (i; 0 .. ShapesA.length)
        {
            static if (i != axis)
            {
                static assert(ShapesA[i] == ShapesB[i],
                    "Dimension " ~ i.stringof ~ " must match for concat");
            }
        }
        
        enum ConcatSize = ShapesA[axis] + ShapesB[axis];
        
        auto node = new ConcatNode(axis);
        node.inputs = [a.node, b.node];
        
        // Build output dimensions: same as a except concat axis
        size_t[ShapesA.length] outputDims = a.dims;
        outputDims[axis] = a.dims[axis] + b.dims[axis];
        
        // Build output shape type: replace concat axis dimension
        alias OutputShapes = AliasSeq!(ShapesA[0..axis], ConcatSize, ShapesA[axis+1..$]);
        
        return TypedNode!(T, OutputShapes)(node, outputDims);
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

@("TypedBuilder broadcast operation")
unittest
{
    import evaluator : Evaluator;
    import dshould;
    
    auto backend = new CPUBackend();
    auto builder = TypedBuilder(backend);
    
    // Example: Add bias to batch
    // a: <4, 3> (batch of 4, features of 3)
    // b: <3> (bias vector)
    // Want: a + broadcast(b, axis=0, size=4) -> <4, 3>
    
    enum v4 = value(4);
    enum v3 = value(3);
    
    auto a = builder.parameter!(float, v4, v3)([4, 3], false);
    auto b = builder.parameter!(float, v3)([3], false);
    
    builder.upload(a, [
        1.0f, 2.0f, 3.0f,
        4.0f, 5.0f, 6.0f,
        7.0f, 8.0f, 9.0f,
        10.0f, 11.0f, 12.0f
    ]);
    builder.upload(b, [100.0f, 200.0f, 300.0f]);
    
    // Broadcast b from <3> to <4, 3>
    auto b_broadcast = builder.broadcast!(float, 0, v4)(b, 4);
    
    // Add: a + b_broadcast
    auto result = builder.add(a, b_broadcast);
    
    // Execute
    auto eval = new Evaluator(backend, result.node);
    auto output = eval.materialize();
    
    auto resultData = cast(float[])backend.download(output.buffer, 12 * float.sizeof);
    
    // Each row should have bias added
    resultData.should.equal([
        101.0f, 202.0f, 303.0f,
        104.0f, 205.0f, 306.0f,
        107.0f, 208.0f, 309.0f,
        110.0f, 211.0f, 312.0f
    ]);
}

@("TypedBuilder concat operation")
unittest
{
    import evaluator : Evaluator;
    import dshould;
    
    auto backend = new CPUBackend();
    auto builder = TypedBuilder(backend);
    
    // Concatenate two tensors along last axis
    // a: <2, 3>, b: <2, 1> -> result: <2, 4>
    
    enum v2 = value(2);
    enum v3 = value(3);
    enum v1 = value(1);
    enum v4 = value(4);  // 3 + 1 = 4
    
    auto a = builder.parameter!(float, v2, v3)([2, 3], false);
    auto b = builder.parameter!(float, v2, v1)([2, 1], false);
    
    builder.upload(a, [1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f]);
    builder.upload(b, [10.0f, 20.0f]);
    
    // Concat along axis 1 (columns)
    auto result = builder.concat!1(a, b);
    
    // Execute
    auto eval = new Evaluator(backend, result.node);
    auto output = eval.materialize();
    
    auto resultData = cast(float[])backend.download(output.buffer, 8 * float.sizeof);
    
    // Expected: [[1,2,3,10], [4,5,6,20]]
    resultData.should.equal([1.0f, 2.0f, 3.0f, 10.0f, 4.0f, 5.0f, 6.0f, 20.0f]);
}

@("TypedBuilder sum operation")
unittest
{
    import evaluator : Evaluator;
    import dshould;
    
    auto backend = new CPUBackend();
    auto builder = TypedBuilder(backend);
    
    // Sum along axis 0: <2, 3> -> <3>
    enum v2 = value(2);
    enum v3 = value(3);
    
    auto a = builder.parameter!(float, v2, v3)([2, 3], false);
    builder.upload(a, [1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f]);
    
    // Sum along axis 0 (rows)
    auto result = builder.sum!0(a);
    
    // Execute
    auto eval = new Evaluator(backend, result.node);
    auto output = eval.materialize();
    
    auto resultData = cast(float[])backend.download(output.buffer, 3 * float.sizeof);
    
    // Expected: [1+4, 2+5, 3+6] = [5, 7, 9]
    resultData.should.equal([5.0f, 7.0f, 9.0f]);
}

@("TypedBuilder max operation")
unittest
{
    import evaluator : Evaluator;
    import dshould;
    
    auto backend = new CPUBackend();
    auto builder = TypedBuilder(backend);
    
    // Max along axis 1: <2, 3> -> <2>
    enum v2 = value(2);
    enum v3 = value(3);
    
    auto a = builder.parameter!(float, v2, v3)([2, 3], false);
    builder.upload(a, [1.0f, 5.0f, 3.0f, 4.0f, 2.0f, 6.0f]);
    
    // Max along axis 1 (columns)
    auto result = builder.max!1(a);
    
    // Execute
    auto eval = new Evaluator(backend, result.node);
    auto output = eval.materialize();
    
    auto resultData = cast(float[])backend.download(output.buffer, 2 * float.sizeof);
    
    // Expected: [max(1,5,3), max(4,2,6)] = [5, 6]
    resultData.should.equal([5.0f, 6.0f]);
}
