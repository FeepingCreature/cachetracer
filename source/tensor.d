/**
 * Tensor type system with compile-time shape checking using symbolic values.
 * 
 * NOTE: This file is currently UNUSED in the actual implementation.
 * The runtime system uses TensorView (backend.d) and TensorValue (builder.d) instead.
 * This file is kept for reference and may be useful for future CPU-only operations.
 * 
 * See backend.d for the architecture explanation.
 */
module tensor;

import symbolic;
import std.conv : to;
import std.meta;

/**
 * Extract the rank (number of dimensions) from a Shapes tuple.
 */
template Rank(Shapes...)
{
    enum size_t Rank = Shapes.length;
}

enum isValue(alias value) = is(typeof(value) : Value!(coeff, vars), long coeff, string[] vars);

/**
 * Tensor type with compile-time shape checking.
 * 
 * Tensors are typed views over untyped buffers. They do not own their data.
 * This design allows:
 * - Multiple tensors to view the same buffer with different types/shapes
 * - Separation of allocation from computation
 * - Future support for tensors of structs and custom types
 * - Easy buffer pooling and reuse
 * 
 * Template parameters:
 *   T - Element type (float, double, int, struct, etc.)
 *   Shapes - Tuple of Value types representing dimensions
 * 
 * Example:
 *   auto buf = new ubyte[784 * 128 * float.sizeof];
 *   auto tensor = Tensor!(float, value!784, value!128)(buf, [784, 128]);
 */
struct Tensor(T, Shapes...)
if (allSatisfy!(isValue, Shapes))
{
    alias ElementType = T;
    alias ShapeTypes = AliasSeq!Shapes;
    enum size_t rank = Rank!Shapes;
    
    /**
     * Runtime dimension sizes.
     * For constant dimensions (Value!5), this holds the constant value.
     * For symbolic dimensions (Value!"batch"), this holds the actual runtime size.
     */
    size_t[rank] dims;
    
    /**
     * Strides for each dimension (in elements, not bytes).
     * stride[i] = number of elements to skip to move one step in dimension i.
     * For contiguous tensors: stride[i] = product of dims[i+1..$]
     */
    size_t[rank] strides;
    
    /**
     * Offset into the data buffer (in elements, not bytes).
     */
    size_t offset = 0;
    
    /**
     * Reference to untyped backing buffer.
     * The tensor does not own this buffer - it's just a view.
     */
    ubyte[] buffer;
    
    /**
     * Constructor with buffer and runtime dimension sizes.
     * For constant dimensions, the runtime size must match the compile-time constant.
     * For symbolic dimensions, any size is allowed.
     * 
     * The buffer must be large enough to hold the tensor data.
     */
    this(ubyte[] buf, size_t[rank] runtimeDims...)
    {
        // Validate and set dimensions
        static foreach (i, Shape; Shapes)
        {
            static if (Shape.variables.length == 0)
            {
                // Constant dimension - must match
                assert(runtimeDims[i] == Shape.coefficient,
                    "Runtime dimension " ~ i.stringof ~ " = " ~ runtimeDims[i].to!string ~
                    " does not match compile-time constant " ~ Shape.coefficient.stringof);
                dims[i] = Shape.coefficient;
            }
            else
            {
                // Symbolic dimension - accept any size
                dims[i] = runtimeDims[i];
            }
        }
        
        // Calculate strides (row-major, C-style)
        calculateStrides();
        
        // Validate buffer size
        size_t requiredBytes = totalSize() * T.sizeof;
        assert(buf.length >= requiredBytes,
            "Buffer too small: need " ~ requiredBytes.to!string ~ 
            " bytes, got " ~ buf.length.to!string);
        
        buffer = buf;
    }
    
    /**
     * Convenience constructor that allocates a new buffer.
     * Note: The tensor does not own this buffer - caller must manage lifetime.
     */
    static Tensor allocate(size_t[rank] runtimeDims...)
    {
        size_t totalElements = 1;
        foreach (dim; runtimeDims)
            totalElements *= dim;
        
        auto buf = new ubyte[totalElements * T.sizeof];
        return Tensor(buf, runtimeDims);
    }
    
    /**
     * Calculate total number of elements.
     */
    size_t totalSize() const
    {
        size_t total = 1;
        foreach (dim; dims)
            total *= dim;
        return total;
    }
    
    /**
     * Calculate strides for contiguous layout.
     */
    private void calculateStrides()
    {
        if (rank == 0)
            return;
        
        strides[rank - 1] = 1;
        foreach_reverse (i; 0 .. rank - 1)
        {
            strides[i] = strides[i + 1] * dims[i + 1];
        }
    }
    
    /**
     * Check if tensor is contiguous (no gaps in memory).
     */
    bool isContiguous() const
    {
        if (rank == 0)
            return true;
        
        size_t expectedStride = 1;
        foreach_reverse (i; 0 .. rank)
        {
            if (strides[i] != expectedStride)
                return false;
            expectedStride *= dims[i];
        }
        return true;
    }
    
    /**
     * Get linear index from multi-dimensional indices.
     */
    size_t linearIndex(size_t[rank] indices...) const
    {
        size_t idx = offset;
        static foreach (i; 0 .. rank)
        {
            idx += indices[i] * strides[i];
        }
        return idx;
    }
    
    /**
     * Element access (for CPU tensors).
     * Interprets the untyped buffer as an array of T.
     */
    ref T opIndex(size_t[rank] indices...)
    {
        size_t byteOffset = linearIndex(indices) * T.sizeof;
        return (cast(T*)buffer.ptr)[linearIndex(indices)];
    }
    
    /**
     * Get a typed slice of the buffer for direct access.
     * Use with caution - assumes contiguous layout.
     */
    T[] data()
    {
        assert(isContiguous(), "data() requires contiguous tensor");
        size_t byteOffset = offset * T.sizeof;
        size_t numElements = totalSize();
        return (cast(T*)(buffer.ptr + byteOffset))[0 .. numElements];
    }
    
    /**
     * String representation for debugging.
     */
    string toString() const
    {
        string result = "Tensor!(";
        result ~= T.stringof;
        static foreach (i, Shape; Shapes)
        {
            result ~= ", " ~ Shape.toString();
        }
        result ~= ")(dims=[";
        foreach (i, dim; dims)
        {
            if (i > 0) result ~= ", ";
            result ~= dim.to!string;
        }
        result ~= "])";
        return result;
    }
}

/**
 * Helper function to create a tensor with inferred element type.
 */
auto tensor(T, Shapes...)(size_t[Shapes.length] dims...)
{
    return Tensor!(T, Shapes)(dims);
}

// Unit tests
unittest
{
    import std.stdio;
    
    // Test constant dimensions
    {
        auto t = Tensor!(float, value!3, value!4).allocate([3, 4]);
        assert(t.rank == 2);
        assert(t.dims == [3, 4]);
        assert(t.totalSize() == 12);
        assert(t.strides == [4, 1]);
        assert(t.isContiguous());
    }
    
    // Test symbolic dimensions
    {
        auto t = Tensor!(float, value!"batch", value!784).allocate([32, 784]);
        assert(t.rank == 2);
        assert(t.dims == [32, 784]);
        assert(t.totalSize() == 32 * 784);
        assert(t.strides == [784, 1]);
    }
    
    // Test mixed dimensions
    {
        auto t = Tensor!(float, value!"batch", value!28, value!28).allocate([16, 28, 28]);
        assert(t.rank == 3);
        assert(t.dims == [16, 28, 28]);
        assert(t.totalSize() == 16 * 28 * 28);
        assert(t.strides == [784, 28, 1]);
    }
    
    // Test element access
    {
        auto t = Tensor!(float, value!2, value!3).allocate([2, 3]);
        t[0, 0] = 1.0f;
        t[0, 1] = 2.0f;
        t[1, 2] = 3.0f;
        assert(t[0, 0] == 1.0f);
        assert(t[0, 1] == 2.0f);
        assert(t[1, 2] == 3.0f);
    }
    
    // Test linear indexing
    {
        auto t = Tensor!(float, value!2, value!3).allocate([2, 3]);
        assert(t.linearIndex(0, 0) == 0);
        assert(t.linearIndex(0, 1) == 1);
        assert(t.linearIndex(0, 2) == 2);
        assert(t.linearIndex(1, 0) == 3);
        assert(t.linearIndex(1, 1) == 4);
        assert(t.linearIndex(1, 2) == 5);
    }
    
    // Test multiple views on same buffer
    {
        auto buf = new ubyte[12 * float.sizeof];
        auto t1 = Tensor!(float, value!3, value!4)(buf, [3, 4]);
        auto t2 = Tensor!(float, value!12)(buf, [12]);  // 1D view of same data
        
        t1[0, 0] = 1.0f;
        t1[1, 2] = 2.0f;
        
        assert(t2[0] == 1.0f);  // Same element
        assert(t2[6] == 2.0f);  // 1*4 + 2 = 6
    }
    
    // Test buffer size validation
    {
        auto smallBuf = new ubyte[10];  // Too small
        bool caught = false;
        try {
            auto t = Tensor!(float, value!3, value!4)(smallBuf, [3, 4]);
        } catch (Error e) {
            caught = true;
        }
        assert(caught, "Should have caught buffer size error");
    }
}

// Compile-time shape checking tests
unittest
{
    // These should compile
    static assert(__traits(compiles, {
        auto t1 = Tensor!(float, value!784, value!128).allocate([784, 128]);
        auto t2 = Tensor!(float, value!"batch", value!10).allocate([32, 10]);
        auto t3 = Tensor!(double, value!(2, "n"), value!5).allocate([10, 5]);
    }));
    
    // These should fail at compile time (wrong number of dimensions)
    static assert(!__traits(compiles, {
        auto t = Tensor!(float, value!784, value!128).allocate([784]);  // Too few dims
    }));
    
    static assert(!__traits(compiles, {
        auto t = Tensor!(float, value!784).allocate([784, 128]);  // Too many dims
    }));
}
