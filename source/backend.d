/**
 * Backend abstraction for tensor operations.
 * 
 * The backend is responsible for:
 * - Buffer allocation and management
 * - Actual computation (CPU, GPU, etc.)
 * - Memory transfers
 * 
 * All operations are IN-PLACE and mutating.
 * The backend works with untyped buffers and simple runtime shape information.
 * Type safety is provided by the TypedBuilder layer on top.
 */
module backend;

import std.conv : to;

/**
 * Opaque buffer ID.
 * Only has meaning within a specific backend instance.
 */
struct BufferID
{
    size_t id;
    
    bool opEquals(const BufferID other) const
    {
        return id == other.id;
    }
}

/**
 * Runtime tensor metadata (untyped).
 * This is what the backend works with internally.
 */
struct TensorView
{
    BufferID buffer;      // Which buffer this tensor views
    immutable(size_t)[] dims;        // Runtime dimensions
    immutable(size_t)[] strides;     // Strides (in elements)
    size_t offset;        // Offset into buffer (in elements)
    size_t elementSize;   // Size of each element in bytes
    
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
     * Check if tensor is contiguous.
     */
    bool isContiguous() const
    {
        if (dims.length == 0)
            return true;
        
        size_t expectedStride = 1;
        foreach_reverse (i; 0 .. dims.length)
        {
            if (strides[i] != expectedStride)
                return false;
            expectedStride *= dims[i];
        }
        return true;
    }
}

/**
 * Backend interface.
 * 
 * All operations are IN-PLACE and mutating.
 * All methods work with untyped TensorView structs.
 * Type safety is enforced at the TypedBuilder layer.
 */
interface Backend
{
    /**
     * Allocate a new buffer.
     * Returns an opaque buffer ID.
     */
    BufferID allocate(size_t bytes);
    
    /**
     * Free a buffer.
     */
    void free(BufferID buffer);
    
    /**
     * Upload data to a buffer.
     */
    void upload(BufferID buffer, const ubyte[] data);
    
    /**
     * Download data from a buffer.
     */
    ubyte[] download(BufferID buffer, size_t bytes);
    
    /**
     * Fill buffer with zeros (in-place).
     */
    void zero(TensorView view);
    
    /**
     * Copy data between tensors (in-place write to dst).
     */
    void copy(TensorView dst, TensorView src);
    
    // Unary operations (in-place write to output)
    void neg(TensorView output, TensorView input);
    void exp(TensorView output, TensorView input);
    void log(TensorView output, TensorView input);
    void relu(TensorView output, TensorView input);
    void sqrt(TensorView output, TensorView input);
    
    // Binary operations (in-place write to output)
    void add(TensorView output, TensorView a, TensorView b);
    void mul(TensorView output, TensorView a, TensorView b);
    void sub(TensorView output, TensorView a, TensorView b);
    void div(TensorView output, TensorView a, TensorView b);
    
    // Reduce operations (in-place write to output)
    void sum(TensorView output, TensorView input, size_t axis);
    void max(TensorView output, TensorView input, size_t axis);
    
    // Movement operations (these just create new views, no data movement)
    TensorView reshape(TensorView input, size_t[] newDims);
    TensorView permute(TensorView input, size_t[] axes);
    TensorView slice(TensorView input, size_t[] starts, size_t[] ends);
}

/**
 * Simple CPU backend for testing and reference.
 */
class CPUBackend : Backend
{
    private ubyte[][] buffers;
    private size_t nextID = 1;
    
    BufferID allocate(size_t bytes)
    {
        auto id = BufferID(nextID++);
        if (id.id >= buffers.length)
            buffers.length = id.id + 1;
        buffers[id.id] = new ubyte[bytes];
        return id;
    }
    
    void free(BufferID buffer)
    {
        if (buffer.id < buffers.length)
            buffers[buffer.id] = null;
    }
    
    void upload(BufferID buffer, const ubyte[] data)
    {
        assert(buffer.id < buffers.length);
        assert(buffers[buffer.id].length >= data.length);
        buffers[buffer.id][0 .. data.length] = data[];
    }
    
    ubyte[] download(BufferID buffer, size_t bytes)
    {
        assert(buffer.id < buffers.length);
        assert(buffers[buffer.id].length >= bytes);
        return buffers[buffer.id][0 .. bytes].dup;
    }
    
    void zero(TensorView view)
    {
        assert(view.buffer.id < buffers.length);
        auto buf = buffers[view.buffer.id];
        size_t byteOffset = view.offset * view.elementSize;
        size_t byteSize = view.totalSize() * view.elementSize;
        buf[byteOffset .. byteOffset + byteSize] = 0;
    }
    
    void copy(TensorView dst, TensorView src)
    {
        assert(dst.totalSize() == src.totalSize());
        assert(dst.elementSize == src.elementSize);
        
        auto dstBuf = buffers[dst.buffer.id];
        auto srcBuf = buffers[src.buffer.id];
        
        // Simple contiguous copy for now
        // TODO: Handle strides properly
        assert(dst.isContiguous() && src.isContiguous());
        
        size_t dstByteOffset = dst.offset * dst.elementSize;
        size_t srcByteOffset = src.offset * src.elementSize;
        size_t byteSize = dst.totalSize() * dst.elementSize;
        
        dstBuf[dstByteOffset .. dstByteOffset + byteSize] = 
            srcBuf[srcByteOffset .. srcByteOffset + byteSize];
    }
    
    // Unary operations - simple CPU implementations
    void neg(TensorView output, TensorView input)
    {
        assert(output.elementSize == float.sizeof);
        auto outData = cast(float*)buffers[output.buffer.id].ptr;
        auto inData = cast(float*)buffers[input.buffer.id].ptr;
        
        foreach (i; 0 .. output.totalSize())
            outData[output.offset + i] = -inData[input.offset + i];
    }
    
    void exp(TensorView output, TensorView input)
    {
        import std.math : exp;
        assert(output.elementSize == float.sizeof);
        auto outData = cast(float*)buffers[output.buffer.id].ptr;
        auto inData = cast(float*)buffers[input.buffer.id].ptr;
        
        foreach (i; 0 .. output.totalSize())
            outData[output.offset + i] = exp(inData[input.offset + i]);
    }
    
    void log(TensorView output, TensorView input)
    {
        import std.math : log;
        assert(output.elementSize == float.sizeof);
        auto outData = cast(float*)buffers[output.buffer.id].ptr;
        auto inData = cast(float*)buffers[input.buffer.id].ptr;
        
        foreach (i; 0 .. output.totalSize())
            outData[output.offset + i] = log(inData[input.offset + i]);
    }
    
    void relu(TensorView output, TensorView input)
    {
        import std.algorithm : max;
        assert(output.elementSize == float.sizeof);
        auto outData = cast(float*)buffers[output.buffer.id].ptr;
        auto inData = cast(float*)buffers[input.buffer.id].ptr;
        
        foreach (i; 0 .. output.totalSize())
            outData[output.offset + i] = max(0.0f, inData[input.offset + i]);
    }
    
    void sqrt(TensorView output, TensorView input)
    {
        import std.math : sqrt;
        assert(output.elementSize == float.sizeof);
        auto outData = cast(float*)buffers[output.buffer.id].ptr;
        auto inData = cast(float*)buffers[input.buffer.id].ptr;
        
        foreach (i; 0 .. output.totalSize())
            outData[output.offset + i] = sqrt(inData[input.offset + i]);
    }
    
    // Binary operations
    void add(TensorView output, TensorView a, TensorView b)
    {
        assert(output.elementSize == float.sizeof);
        auto outData = cast(float*)buffers[output.buffer.id].ptr;
        auto aData = cast(float*)buffers[a.buffer.id].ptr;
        auto bData = cast(float*)buffers[b.buffer.id].ptr;
        
        foreach (i; 0 .. output.totalSize())
            outData[output.offset + i] = aData[a.offset + i] + bData[b.offset + i];
    }
    
    void mul(TensorView output, TensorView a, TensorView b)
    {
        assert(output.elementSize == float.sizeof);
        auto outData = cast(float*)buffers[output.buffer.id].ptr;
        auto aData = cast(float*)buffers[a.buffer.id].ptr;
        auto bData = cast(float*)buffers[b.buffer.id].ptr;
        
        foreach (i; 0 .. output.totalSize())
            outData[output.offset + i] = aData[a.offset + i] * bData[b.offset + i];
    }
    
    void sub(TensorView output, TensorView a, TensorView b)
    {
        assert(output.elementSize == float.sizeof);
        auto outData = cast(float*)buffers[output.buffer.id].ptr;
        auto aData = cast(float*)buffers[a.buffer.id].ptr;
        auto bData = cast(float*)buffers[b.buffer.id].ptr;
        
        foreach (i; 0 .. output.totalSize())
            outData[output.offset + i] = aData[a.offset + i] - bData[b.offset + i];
    }
    
    void div(TensorView output, TensorView a, TensorView b)
    {
        assert(output.elementSize == float.sizeof);
        auto outData = cast(float*)buffers[output.buffer.id].ptr;
        auto aData = cast(float*)buffers[a.buffer.id].ptr;
        auto bData = cast(float*)buffers[b.buffer.id].ptr;
        
        foreach (i; 0 .. output.totalSize())
            outData[output.offset + i] = aData[a.offset + i] / bData[b.offset + i];
    }
    
    // Reduce operations (simplified - just reduce to scalar for now)
    void sum(TensorView output, TensorView input, size_t axis)
    {
        // TODO: Implement proper axis reduction
        assert(false, "Not implemented yet");
    }
    
    void max(TensorView output, TensorView input, size_t axis)
    {
        // TODO: Implement proper axis reduction
        assert(false, "Not implemented yet");
    }
    
    // Movement operations (create new views)
    TensorView reshape(TensorView input, size_t[] newDims)
    {
        assert(input.isContiguous(), "Can only reshape contiguous tensors");
        
        size_t newTotal = 1;
        foreach (dim; newDims)
            newTotal *= dim;
        assert(newTotal == input.totalSize(), "Reshape must preserve total size");
        
        // Calculate new strides
        size_t[] newStrides = new size_t[newDims.length];
        if (newDims.length > 0)
        {
            newStrides[$ - 1] = 1;
            foreach_reverse (i; 0 .. newDims.length - 1)
                newStrides[i] = newStrides[i + 1] * newDims[i + 1];
        }
        
        return TensorView(
            input.buffer,
            newDims.dup,
            newStrides.idup,
            input.offset,
            input.elementSize
        );
    }
    
    TensorView permute(TensorView input, size_t[] axes)
    {
        assert(axes.length == input.dims.length);
        
        size_t[] newDims = new size_t[axes.length];
        size_t[] newStrides = new size_t[axes.length];
        
        foreach (i, axis; axes)
        {
            newDims[i] = input.dims[axis];
            newStrides[i] = input.strides[axis];
        }
        
        return TensorView(
            input.buffer,
            newDims.idup,
            newStrides.idup,
            input.offset,
            input.elementSize
        );
    }
    
    TensorView slice(TensorView input, size_t[] starts, size_t[] ends)
    {
        assert(starts.length == input.dims.length);
        assert(ends.length == input.dims.length);
        
        size_t[] newDims = new size_t[input.dims.length];
        size_t newOffset = input.offset;
        
        foreach (i; 0 .. input.dims.length)
        {
            assert(starts[i] < ends[i]);
            assert(ends[i] <= input.dims[i]);
            newDims[i] = ends[i] - starts[i];
            newOffset += starts[i] * input.strides[i];
        }
        
        return TensorView(
            input.buffer,
            newDims.idup,
            input.strides.idup,
            newOffset,
            input.elementSize
        );
    }
}

// Unit tests for stride handling
unittest
{
    import std.stdio;
    
    auto backend = new CPUBackend();
    
    // Test that non-contiguous tensors (after permute) are handled correctly
    {
        // Create a 2x3 matrix
        auto bufA = backend.allocate(6 * float.sizeof);
        auto bufB = backend.allocate(6 * float.sizeof);
        auto bufC = backend.allocate(6 * float.sizeof);
        
        auto a = TensorView(bufA, [2UL, 3UL].idup, [3UL, 1UL].idup, 0, float.sizeof);
        auto b = TensorView(bufB, [2UL, 3UL].idup, [3UL, 1UL].idup, 0, float.sizeof);
        auto c = TensorView(bufC, [2UL, 3UL].idup, [3UL, 1UL].idup, 0, float.sizeof);
        
        // Upload data to a: [[1, 2, 3], [4, 5, 6]]
        backend.upload(bufA, cast(ubyte[])[1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f]);
        backend.upload(bufB, cast(ubyte[])[10.0f, 20.0f, 30.0f, 40.0f, 50.0f, 60.0f]);
        
        // Transpose a and b (swap dimensions)
        auto aT = backend.permute(a, [1, 0]);  // Now 3x2, strides=[1, 3]
        auto bT = backend.permute(b, [1, 0]);  // Now 3x2, strides=[1, 3]
        auto cT = backend.permute(c, [1, 0]);  // Now 3x2, strides=[1, 3]
        
        // aT is now [[1, 4], [2, 5], [3, 6]] (non-contiguous!)
        // bT is now [[10, 40], [20, 50], [30, 60]] (non-contiguous!)
        
        assert(!aT.isContiguous(), "Transposed tensor should not be contiguous");
        assert(!bT.isContiguous(), "Transposed tensor should not be contiguous");
        
        // This should fail with current implementation because it assumes contiguous layout
        backend.add(cT, aT, bT);
        
        auto result = backend.download(bufC, 6 * float.sizeof);
        auto resultFloats = cast(float[])result;
        
        // Expected result (in original layout): [[11, 22, 33], [44, 55, 66]]
        // Which is: [11, 22, 33, 44, 55, 66]
        writeln("Result: ", resultFloats);
        assert(resultFloats[0] == 11.0f, "Expected 1+10=11");
        assert(resultFloats[1] == 22.0f, "Expected 2+20=22");
        assert(resultFloats[2] == 33.0f, "Expected 3+30=33");
        assert(resultFloats[3] == 44.0f, "Expected 4+40=44");
        assert(resultFloats[4] == 55.0f, "Expected 5+50=55");
        assert(resultFloats[5] == 66.0f, "Expected 6+60=66");
    }
}
