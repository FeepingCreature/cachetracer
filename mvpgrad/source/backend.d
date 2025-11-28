/**
 * Backend abstraction for tensor operations.
 * 
 * ARCHITECTURE:
 * - Backend (this file): Untyped, runtime operations on buffers
 *   - Works with TensorView (runtime metadata)
 *   - Handles actual computation (CPU/GPU)
 *   - No templates, no compile-time checking
 * 
 * - TypedBuilder (builder.d): Compile-time type-safe wrapper
 *   - Works with TensorValue!(T, Shapes...) (typed references)
 *   - Enforces shape compatibility at compile time
 *   - Forwards to Backend after type checking
 * 
 * - Tensor (tensor.d): UNUSED - kept for reference only
 *   - Original design with owned buffers
 *   - Superseded by TensorView/TensorValue approach
 * 
 * All operations are IN-PLACE and mutating.
 * Tensors are views over untyped buffers - they don't own data.
 */
module backend;

import std.conv : to;
import std.format;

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
     * Helper to upload float array directly.
     */
    final void uploadFloats(BufferID buffer, const float[] data)
    {
        upload(buffer, cast(const ubyte[])data);
    }

    /**
     * Download data from multiple buffers.
     * 
     * This is the synchronization point - all pending operations affecting
     * these buffers must complete before data is returned.
     * 
     * For CPU backend: Operations are immediate, just copies data.
     * For GPU backend: Flushes and executes all pending compute shaders,
     * then downloads results.
     * 
     * Params:
     *   buffers = Array of buffer IDs to download
     *   byteCounts = Array of byte counts for each buffer
     * 
     * Returns: Array of byte arrays, one per buffer
     */
    ubyte[][] download(BufferID[] buffers, size_t[] byteCounts);
    
    /**
     * Fill buffer with zeros (in-place).
     */
    void zero(TensorView view);
    
    /**
     * Allocate a new contiguous tensor with the given dimensions.
     * Returns a TensorView with contiguous strides.
     */
    final TensorView allocateTensor(size_t[] dims, size_t elementSize = float.sizeof)
    {
        // Calculate total size
        size_t totalSize = 1;
        foreach (dim; dims)
            totalSize *= dim;
        
        auto buffer = allocate(totalSize * elementSize);
        
        // Calculate contiguous strides
        size_t[] strides = new size_t[dims.length];
        if (dims.length > 0)
        {
            strides[$ - 1] = 1;
            foreach_reverse (i; 0 .. dims.length - 1)
                strides[i] = strides[i + 1] * dims[i + 1];
        }
        
        return TensorView(
            buffer,
            dims.idup,
            strides.idup,
            0,
            elementSize
        );
    }
    
    /**
     * Download multiple tensor views as float arrays.
     * This is the main synchronization point for getting data back from the backend.
     */
    final float[][] downloadFloats(TensorView[] views)
    {
        // Build buffer and size arrays
        BufferID[] buffers = new BufferID[views.length];
        size_t[] byteCounts = new size_t[views.length];
        
        foreach (i, view; views)
        {
            buffers[i] = view.buffer;
            byteCounts[i] = view.totalSize() * view.elementSize;
        }
        
        // Download all at once
        ubyte[][] rawData = download(buffers, byteCounts);
        
        // Convert to float arrays
        float[][] result = new float[][views.length];
        foreach (i, raw; rawData)
        {
            result[i] = cast(float[])raw;
        }
        
        return result;
    }
    
    /**
     * Download a single tensor view as a float array.
     * Convenience wrapper around downloadFloats.
     */
    final float[] downloadFloats(TensorView view)
    {
        return downloadFloats([view])[0];
    }
    
    /**
     * Allocate a new contiguous buffer with the same shape as the reference.
     * Returns a TensorView with contiguous strides (not copied from reference).
     */
    final TensorView allocateLike(TensorView reference)
    {
        size_t totalSize = reference.totalSize();
        auto buffer = allocate(totalSize * reference.elementSize);
        
        // Calculate contiguous strides
        size_t[] strides = new size_t[reference.dims.length];
        if (reference.dims.length > 0)
        {
            strides[$ - 1] = 1;
            foreach_reverse (i; 0 .. reference.dims.length - 1)
                strides[i] = strides[i + 1] * reference.dims[i + 1];
        }
        
        return TensorView(
            buffer,
            reference.dims,
            strides.idup,
            0,
            reference.elementSize
        );
    }
    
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
    void sin(TensorView output, TensorView input);
    void cos(TensorView output, TensorView input);
    void tanh(TensorView output, TensorView input);
    
    // Binary operations (in-place write to output)
    void add(TensorView output, TensorView a, TensorView b);
    void mul(TensorView output, TensorView a, TensorView b);
    void sub(TensorView output, TensorView a, TensorView b);
    void div(TensorView output, TensorView a, TensorView b);
    
    // Element-wise masking: output = a * (b > 0)
    void mulMask(TensorView output, TensorView a, TensorView b);
    
    // Matrix multiplication: output = a @ b
    // a: (M, K), b: (K, N) -> output: (M, N)
    void matmul(TensorView output, TensorView a, TensorView b);
    
    // Reduce operations (in-place write to output)
    void sum(TensorView output, TensorView input, size_t axis);
    void max(TensorView output, TensorView input, size_t axis);
    
    // Broadcast operation: expand reduced tensor back to original shape
    // Used for sum/max backward passes
    void broadcast(TensorView output, TensorView input, size_t axis);
    
    // Max backward: set gradient where input == max_output
    void maxBackward(TensorView gradInput, TensorView gradOutput, TensorView input, TensorView output, size_t axis);
    
    // Concatenate two tensors along an axis
    void concat(TensorView output, TensorView a, TensorView b, size_t axis);
    
    // Movement operations (these just create new views, no data movement)
    TensorView reshape(TensorView input, size_t[] newDims);
    TensorView permute(TensorView input, size_t[] axes);
    TensorView slice(TensorView input, size_t[] starts, size_t[] ends);
}

/**
 * Helper struct to iterate over tensor indices in stride order.
 * Returns linear indices into the buffer.
 */
private struct StrideIterator
{
    immutable(size_t)[] dims;
    immutable(size_t)[] strides;
    size_t offset;
    size_t[] currentIndices;
    bool done;
    
    this(TensorView view)
    {
        dims = view.dims;
        strides = view.strides;
        offset = view.offset;
        currentIndices = new size_t[dims.length];
        done = view.totalSize() == 0;
    }
    
    bool empty() const
    {
        return done;
    }
    
    /**
     * Get linear buffer index for current position.
     */
    size_t front() const
    {
        size_t idx = offset;
        foreach (i, ci; currentIndices)
            idx += ci * strides[i];
        return idx;
    }
    
    /**
     * Get current multi-dimensional indices.
     */
    const(size_t)[] indices() const
    {
        return currentIndices;
    }
    
    void popFront()
    {
        // Increment indices in row-major order
        if (dims.length == 0)
        {
            done = true;
            return;
        }
        
        foreach_reverse (i; 0 .. dims.length)
        {
            currentIndices[i]++;
            if (currentIndices[i] < dims[i])
                return;
            currentIndices[i] = 0;
        }
        done = true;
    }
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
    
    ubyte[][] download(BufferID[] bufferIds, size_t[] byteCounts)
    {
        assert(bufferIds.length == byteCounts.length);
        
        ubyte[][] results = new ubyte[][bufferIds.length];
        foreach (i, bufferId; bufferIds)
        {
            assert(bufferId.id < buffers.length);
            assert(buffers[bufferId.id].length >= byteCounts[i]);
            results[i] = buffers[bufferId.id][0 .. byteCounts[i]].dup;
        }
        return results;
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
        assert(dst.totalSize() == src.totalSize(), format!"copying from %s to %s: sizes do not match, %s to %s"(
                src.dims, dst.dims, src.totalSize, dst.totalSize));
        assert(dst.elementSize == src.elementSize);
        assert(dst.elementSize == float.sizeof, "Only float supported for now");
        
        auto dstBuf = buffers[dst.buffer.id];
        auto srcBuf = buffers[src.buffer.id];
        
        auto dstData = cast(float*)dstBuf.ptr;
        auto srcData = cast(float*)srcBuf.ptr;
        
        // Use stride iterators to handle non-contiguous tensors
        auto dstIter = StrideIterator(dst);
        auto srcIter = StrideIterator(src);
        
        while (!dstIter.empty)
        {
            dstData[dstIter.front] = srcData[srcIter.front];
            dstIter.popFront();
            srcIter.popFront();
        }
    }
    
    /**
     * Helper for unary element-wise operations.
     */
    private static void unaryOp(alias op)(CPUBackend backend, TensorView output, TensorView input)
    {
        assert(output.elementSize == float.sizeof);
        assert(output.totalSize() == input.totalSize());
        
        auto outData = cast(float*)backend.buffers[output.buffer.id].ptr;
        auto inData = cast(float*)backend.buffers[input.buffer.id].ptr;
        
        auto outIter = StrideIterator(output);
        auto inIter = StrideIterator(input);
        
        while (!outIter.empty)
        {
            outData[outIter.front] = op(inData[inIter.front]);
            outIter.popFront();
            inIter.popFront();
        }
    }
    
    // Unary operations - simple CPU implementations
    void neg(TensorView output, TensorView input)
    {
        unaryOp!(a => -a)(this, output, input);
    }
    
    void exp(TensorView output, TensorView input)
    {
        import std.math : exp;
        unaryOp!(a => exp(a))(this, output, input);
    }
    
    void log(TensorView output, TensorView input)
    {
        import std.math : log;
        unaryOp!(a => log(a))(this, output, input);
    }
    
    void relu(TensorView output, TensorView input)
    {
        import std.algorithm : max;
        unaryOp!(a => max(0.0f, a))(this, output, input);
    }
    
    void sqrt(TensorView output, TensorView input)
    {
        import std.math : sqrt;
        unaryOp!(a => sqrt(a))(this, output, input);
    }
    
    void sin(TensorView output, TensorView input)
    {
        import std.math : sin;
        unaryOp!(a => sin(a))(this, output, input);
    }
    
    void cos(TensorView output, TensorView input)
    {
        import std.math : cos;
        unaryOp!(a => cos(a))(this, output, input);
    }
    
    void tanh(TensorView output, TensorView input)
    {
        import std.math : tanh;
        unaryOp!(a => tanh(a))(this, output, input);
    }
    
    /**
     * Helper for binary element-wise operations.
     */
    private static void binaryOp(alias op)(CPUBackend backend, TensorView output, TensorView a, TensorView b)
    {
        assert(output.elementSize == float.sizeof);
        assert(output.totalSize() == a.totalSize());
        assert(output.totalSize() == b.totalSize());
        
        auto outData = cast(float*)backend.buffers[output.buffer.id].ptr;
        auto aData = cast(float*)backend.buffers[a.buffer.id].ptr;
        auto bData = cast(float*)backend.buffers[b.buffer.id].ptr;
        
        // Use stride iterators to handle non-contiguous tensors
        auto outIter = StrideIterator(output);
        auto aIter = StrideIterator(a);
        auto bIter = StrideIterator(b);
        
        while (!outIter.empty)
        {
            outData[outIter.front] = op(aData[aIter.front], bData[bIter.front]);
            outIter.popFront();
            aIter.popFront();
            bIter.popFront();
        }
    }
    
    // Binary operations
    void add(TensorView output, TensorView a, TensorView b)
    {
        binaryOp!((a, b) => a + b)(this, output, a, b);
    }
    
    void mul(TensorView output, TensorView a, TensorView b)
    {
        binaryOp!((a, b) => a * b)(this, output, a, b);
    }
    
    void sub(TensorView output, TensorView a, TensorView b)
    {
        binaryOp!((a, b) => a - b)(this, output, a, b);
    }
    
    void div(TensorView output, TensorView a, TensorView b)
    {
        binaryOp!((a, b) => a / b)(this, output, a, b);
    }
    
    void mulMask(TensorView output, TensorView a, TensorView b)
    {
        binaryOp!((a, b) => a * (b > 0.0f ? 1.0f : 0.0f))(this, output, a, b);
    }
    
    void matmul(TensorView output, TensorView a, TensorView b)
    {
        assert(output.elementSize == float.sizeof);
        assert(a.elementSize == float.sizeof);
        assert(b.elementSize == float.sizeof);
        assert(a.dims.length >= 2, "matmul requires at least 2D tensors");
        assert(b.dims.length >= 2, "matmul requires at least 2D tensors");
        assert(output.dims.length >= 2, "matmul output must be at least 2D");
        
        // Get matrix dimensions (last 2 dimensions)
        size_t M = a.dims[$ - 2];
        size_t K = a.dims[$ - 1];
        size_t N = b.dims[$ - 1];
        
        assert(b.dims[$ - 2] == K, "Inner dimensions must match");
        assert(output.dims[$ - 2] == M, format!"Output rows must match a rows: %s[$ - 2] == %s"(output.dims, M));
        assert(output.dims[$ - 1] == N, format!"Output cols must match b cols: %s[$ - 1] == %s"(output.dims, N));
        
        // Validate batch dimensions match
        size_t numBatchDims = a.dims.length - 2;
        assert(b.dims.length - 2 == numBatchDims, "Batch dimensions must match");
        assert(output.dims.length - 2 == numBatchDims, "Output batch dimensions must match");
        
        foreach (i; 0 .. numBatchDims)
        {
            assert(a.dims[i] == b.dims[i], format!"Batch dimension %s must match: %s vs %s"(i, a.dims[i], b.dims[i]));
            assert(output.dims[i] == a.dims[i], format!"Output batch dimension %s must match: %s vs %s"(i, output.dims[i], a.dims[i]));
        }
        
        auto outData = cast(float*)buffers[output.buffer.id].ptr;
        auto aData = cast(float*)buffers[a.buffer.id].ptr;
        auto bData = cast(float*)buffers[b.buffer.id].ptr;
        
        // Zero output first
        zero(output);
        
        // Calculate number of batches
        size_t numBatches = 1;
        foreach (i; 0 .. numBatchDims)
            numBatches *= a.dims[i];
        
        // Perform batched matrix multiplication
        foreach (batch; 0 .. numBatches)
        {
            // Calculate batch indices
            size_t[] batchIndices = new size_t[numBatchDims];
            size_t temp = batch;
            foreach_reverse (i; 0 .. numBatchDims)
            {
                batchIndices[i] = temp % a.dims[i];
                temp /= a.dims[i];
            }
            
            // Calculate batch offsets
            size_t aBatchOffset = a.offset;
            size_t bBatchOffset = b.offset;
            size_t outBatchOffset = output.offset;
            
            foreach (i; 0 .. numBatchDims)
            {
                aBatchOffset += batchIndices[i] * a.strides[i];
                bBatchOffset += batchIndices[i] * b.strides[i];
                outBatchOffset += batchIndices[i] * output.strides[i];
            }
            
            // Matrix multiplication for this batch
            foreach (i; 0 .. M)
            {
                foreach (j; 0 .. N)
                {
                    float sum = 0.0f;
                    foreach (k; 0 .. K)
                    {
                        size_t aIdx = aBatchOffset + i * a.strides[$ - 2] + k * a.strides[$ - 1];
                        size_t bIdx = bBatchOffset + k * b.strides[$ - 2] + j * b.strides[$ - 1];
                        sum += aData[aIdx] * bData[bIdx];
                    }
                    size_t outIdx = outBatchOffset + i * output.strides[$ - 2] + j * output.strides[$ - 1];
                    outData[outIdx] = sum;
                }
            }
        }
    }
    
    // Reduce operations
    void sum(TensorView output, TensorView input, size_t axis)
    {
        assert(output.elementSize == float.sizeof);
        assert(input.elementSize == float.sizeof);
        assert(axis < input.dims.length, "Axis out of bounds");
        
        // Validate output shape: should be input shape with axis dimension removed
        assert(output.dims.length == input.dims.length - 1, "Output should have one fewer dimension");
        size_t outIdx = 0;
        foreach (i; 0 .. input.dims.length)
        {
            if (i != axis)
            {
                assert(output.dims[outIdx] == input.dims[i], "Output shape mismatch");
                outIdx++;
            }
        }
        
        auto outData = cast(float*)buffers[output.buffer.id].ptr;
        auto inData = cast(float*)buffers[input.buffer.id].ptr;
        
        // Zero output first
        zero(output);
        
        // Iterate over input and accumulate into output
        auto inIter = StrideIterator(input);
        
        while (!inIter.empty)
        {
            // Get current input indices directly from iterator
            auto inIndices = inIter.indices();
            
            // Calculate output index (skip the reduced axis)
            size_t outLinearIdx = output.offset;
            outIdx = 0;
            foreach (i; 0 .. input.dims.length)
            {
                if (i != axis)
                {
                    outLinearIdx += inIndices[i] * output.strides[outIdx];
                    outIdx++;
                }
            }
            
            // Accumulate
            outData[outLinearIdx] += inData[inIter.front];
            
            inIter.popFront();
        }
    }
    
    void max(TensorView output, TensorView input, size_t axis)
    {
        assert(output.elementSize == float.sizeof);
        assert(input.elementSize == float.sizeof);
        assert(axis < input.dims.length, "Axis out of bounds");
        
        // Validate output shape: should be input shape with axis dimension removed
        assert(output.dims.length == input.dims.length - 1, "Output should have one fewer dimension");
        size_t outIdx = 0;
        foreach (i; 0 .. input.dims.length)
        {
            if (i != axis)
            {
                assert(output.dims[outIdx] == input.dims[i], "Output shape mismatch");
                outIdx++;
            }
        }
        
        auto outData = cast(float*)buffers[output.buffer.id].ptr;
        auto inData = cast(float*)buffers[input.buffer.id].ptr;
        
        // Initialize output to -infinity
        auto outIter = StrideIterator(output);
        while (!outIter.empty)
        {
            outData[outIter.front] = -float.infinity;
            outIter.popFront();
        }
        
        // Iterate over input and take max
        auto inIter = StrideIterator(input);
        
        while (!inIter.empty)
        {
            // Get current input indices directly from iterator
            auto inIndices = inIter.indices();
            
            // Calculate output index (skip the reduced axis)
            size_t outLinearIdx = output.offset;
            outIdx = 0;
            foreach (i; 0 .. input.dims.length)
            {
                if (i != axis)
                {
                    outLinearIdx += inIndices[i] * output.strides[outIdx];
                    outIdx++;
                }
            }
            
            // Take max
            import std.algorithm : max;
            outData[outLinearIdx] = max(outData[outLinearIdx], inData[inIter.front]);
            
            inIter.popFront();
        }
    }
    
    void broadcast(TensorView output, TensorView input, size_t axis)
    {
        assert(output.elementSize == float.sizeof);
        assert(input.elementSize == float.sizeof);
        assert(axis < output.dims.length, "Axis out of bounds");
        
        // Validate input shape: should be output shape with axis dimension removed
        assert(input.dims.length == output.dims.length - 1, "Input should have one fewer dimension");
        size_t inIdx = 0;
        foreach (i; 0 .. output.dims.length)
        {
            if (i != axis)
            {
                assert(input.dims[inIdx] == output.dims[i], "Shape mismatch");
                inIdx++;
            }
        }
        
        auto outData = cast(float*)buffers[output.buffer.id].ptr;
        auto inData = cast(float*)buffers[input.buffer.id].ptr;
        
        // Iterate over output and copy from input (broadcasting)
        auto outIter = StrideIterator(output);
        
        while (!outIter.empty)
        {
            // Get current output indices directly from iterator
            auto outIndices = outIter.indices();
            
            // Calculate input index (skip the broadcast axis)
            size_t inLinearIdx = input.offset;
            inIdx = 0;
            foreach (i; 0 .. output.dims.length)
            {
                if (i != axis)
                {
                    inLinearIdx += outIndices[i] * input.strides[inIdx];
                    inIdx++;
                }
            }
            
            // Copy (broadcast)
            outData[outIter.front] = inData[inLinearIdx];
            
            outIter.popFront();
        }
    }
    
    void maxBackward(TensorView gradInput, TensorView gradOutput, TensorView input, TensorView output, size_t axis)
    {
        assert(gradInput.elementSize == float.sizeof);
        assert(gradOutput.elementSize == float.sizeof);
        assert(input.elementSize == float.sizeof);
        assert(output.elementSize == float.sizeof);
        assert(axis < input.dims.length, "Axis out of bounds");
        
        auto gradInData = cast(float*)buffers[gradInput.buffer.id].ptr;
        auto gradOutData = cast(float*)buffers[gradOutput.buffer.id].ptr;
        auto inData = cast(float*)buffers[input.buffer.id].ptr;
        auto outData = cast(float*)buffers[output.buffer.id].ptr;
        
        // Zero gradient first
        zero(gradInput);
        
        // Iterate over input and set gradient where input == max
        auto inIter = StrideIterator(input);
        
        while (!inIter.empty)
        {
            // Get current input indices directly from iterator
            auto inIndices = inIter.indices();
            
            // Calculate output index (skip the reduced axis)
            size_t outLinearIdx = output.offset;
            size_t outIdx = 0;
            foreach (i; 0 .. input.dims.length)
            {
                if (i != axis)
                {
                    outLinearIdx += inIndices[i] * output.strides[outIdx];
                    outIdx++;
                }
            }
            
            // Set gradient if this element is the max
            if (inData[inIter.front] == outData[outLinearIdx])
            {
                gradInData[inIter.front] = gradOutData[outLinearIdx];
            }
            
            inIter.popFront();
        }
    }
    
    void concat(TensorView output, TensorView a, TensorView b, size_t axis)
    {
        assert(output.elementSize == float.sizeof);
        assert(a.elementSize == float.sizeof);
        assert(b.elementSize == float.sizeof);
        assert(axis < a.dims.length, "Axis out of bounds");
        assert(a.dims.length == b.dims.length, "Tensors must have same rank");
        assert(a.dims.length == output.dims.length, "Output must have same rank as inputs");
        
        // Validate all dimensions except axis match
        foreach (i; 0 .. a.dims.length)
        {
            if (i != axis)
            {
                assert(a.dims[i] == b.dims[i], format!"Dimension %d must match: %d vs %d"(i, a.dims[i], b.dims[i]));
                assert(output.dims[i] == a.dims[i], format!"Output dimension %d must match input: %d vs %d"(i, output.dims[i], a.dims[i]));
            }
        }
        
        // Validate concatenated dimension
        assert(output.dims[axis] == a.dims[axis] + b.dims[axis],
               format!"Output dimension %d must be sum of inputs: %d != %d + %d"(axis, output.dims[axis], a.dims[axis], b.dims[axis]));
        
        auto outData = cast(float*)buffers[output.buffer.id].ptr;
        auto aData = cast(float*)buffers[a.buffer.id].ptr;
        auto bData = cast(float*)buffers[b.buffer.id].ptr;
        
        // Copy data from a into output[..., 0:a.dims[axis], ...]
        auto aIter = StrideIterator(a);
        while (!aIter.empty)
        {
            auto aIndices = aIter.indices();
            
            // Calculate output index (same indices as a)
            size_t outIdx = output.offset;
            foreach (i; 0 .. a.dims.length)
            {
                outIdx += aIndices[i] * output.strides[i];
            }
            
            outData[outIdx] = aData[aIter.front];
            aIter.popFront();
        }
        
        // Copy data from b into output[..., a.dims[axis]:a.dims[axis]+b.dims[axis], ...]
        auto bIter = StrideIterator(b);
        while (!bIter.empty)
        {
            auto bIndices = bIter.indices();
            
            // Calculate output index (offset by a.dims[axis] along concat axis)
            size_t outIdx = output.offset;
            foreach (i; 0 .. b.dims.length)
            {
                size_t outAxisIdx = (i == axis) ? (bIndices[i] + a.dims[axis]) : bIndices[i];
                outIdx += outAxisIdx * output.strides[i];
            }
            
            outData[outIdx] = bData[bIter.front];
            bIter.popFront();
        }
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

