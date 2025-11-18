/**
 * Tensor type system with compile-time shape checking using symbolic values.
 */
module tensor;

import symbolic;
import std.traits : isNumeric;
import std.conv : to;
import std.meta : AliasSeq;

/**
 * Extract the rank (number of dimensions) from a Shapes tuple.
 */
template Rank(Shapes...)
{
    enum size_t Rank = Shapes.length;
}

/**
 * Validate that all Shapes are Value types.
 */
template ValidateShapes(Shapes...)
{
    static foreach (i, Shape; Shapes)
    {
        static assert(is(Shape : Value!(coeff, vars), long coeff, string[] vars),
            "Shape parameter " ~ i.stringof ~ " must be a Value type");
    }
    enum bool ValidateShapes = true;
}

/**
 * Tensor type with compile-time shape checking.
 * 
 * Template parameters:
 *   T - Element type (float, double, int, etc.)
 *   Shapes - Tuple of Value types representing dimensions
 * 
 * Example:
 *   Tensor!(float, value!784, value!128)  // 784x128 matrix
 *   Tensor!(float, value!"batch", value!784, value!10)  // Batch of 784x10 matrices
 */
struct Tensor(T, Shapes...)
    if (isNumeric!T && ValidateShapes!Shapes)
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
     * Offset into the data buffer (for views/slices).
     */
    size_t offset = 0;
    
    /**
     * Actual data storage.
     * TODO: Replace with OpenGL buffer handle in Stage 1.4
     */
    T[] data;
    
    /**
     * Constructor with runtime dimension sizes.
     * For constant dimensions, the runtime size must match the compile-time constant.
     * For symbolic dimensions, any size is allowed.
     */
    this(size_t[rank] runtimeDims...)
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
        
        // Allocate data
        data = new T[totalSize()];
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
     */
    ref T opIndex(size_t[rank] indices...)
    {
        return data[linearIndex(indices)];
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
        auto t = Tensor!(float, value!3, value!4)([3, 4]);
        assert(t.rank == 2);
        assert(t.dims == [3, 4]);
        assert(t.totalSize() == 12);
        assert(t.strides == [4, 1]);
        assert(t.isContiguous());
    }
    
    // Test symbolic dimensions
    {
        auto t = Tensor!(float, value!"batch", value!784)([32, 784]);
        assert(t.rank == 2);
        assert(t.dims == [32, 784]);
        assert(t.totalSize() == 32 * 784);
        assert(t.strides == [784, 1]);
    }
    
    // Test mixed dimensions
    {
        auto t = Tensor!(float, value!"batch", value!28, value!28)([16, 28, 28]);
        assert(t.rank == 3);
        assert(t.dims == [16, 28, 28]);
        assert(t.totalSize() == 16 * 28 * 28);
        assert(t.strides == [784, 28, 1]);
    }
    
    // Test element access
    {
        auto t = Tensor!(float, value!2, value!3)([2, 3]);
        t[0, 0] = 1.0f;
        t[0, 1] = 2.0f;
        t[1, 2] = 3.0f;
        assert(t[0, 0] == 1.0f);
        assert(t[0, 1] == 2.0f);
        assert(t[1, 2] == 3.0f);
    }
    
    // Test linear indexing
    {
        auto t = Tensor!(float, value!2, value!3)([2, 3]);
        assert(t.linearIndex(0, 0) == 0);
        assert(t.linearIndex(0, 1) == 1);
        assert(t.linearIndex(0, 2) == 2);
        assert(t.linearIndex(1, 0) == 3);
        assert(t.linearIndex(1, 1) == 4);
        assert(t.linearIndex(1, 2) == 5);
    }
}

// Compile-time shape checking tests
unittest
{
    // These should compile
    static assert(__traits(compiles, {
        auto t1 = Tensor!(float, value!784, value!128)([784, 128]);
        auto t2 = Tensor!(float, value!"batch", value!10)([32, 10]);
        auto t3 = Tensor!(double, value!(2, "n"), value!5)([10, 5]);
    }));
    
    // These should fail at compile time (wrong number of dimensions)
    static assert(!__traits(compiles, {
        auto t = Tensor!(float, value!784, value!128)([784]);  // Too few dims
    }));
    
    static assert(!__traits(compiles, {
        auto t = Tensor!(float, value!784)([784, 128]);  // Too many dims
    }));
}
