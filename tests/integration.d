/**
 * Integration tests for TinyGrad-D.
 * 
 * These tests verify that different components work together correctly.
 */
module integration;

import std.stdio;
import builder;
import backend;
import symbolic;

@("Stride handling with mixed contiguous/non-contiguous tensors")
unittest
{
    auto backend = new CPUBackend();
    auto builder = TypedBuilder(backend);
    
    // Create a 2x3 matrix
    enum v2 = value(2);
    enum v3 = value(3);
    auto a = builder.parameter!(float, v2, v3)([2, 3], false);
    auto b = builder.parameter!(float, v3, v2)([3, 2], false);
    auto c = builder.parameter!(float, v3, v2)([3, 2], false);
    
    // Fill a: [[1, 2, 3], [4, 5, 6]]
    builder.upload(a, [1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f]);
    
    // Fill b (3x2): [[10, 20], [30, 40], [50, 60]]
    builder.upload(b, [10.0f, 20.0f, 30.0f, 40.0f, 50.0f, 60.0f]);
    
    // Transpose a to get 3x2 (non-contiguous)
    auto aT = backend.permute(a.node.data, [1, 0]);
    // aT is now [[1, 4], [2, 5], [3, 6]] with strides [1, 3]
    
    // b is already 3x2 and contiguous with strides [2, 1]
    
    assert(!aT.isContiguous(), "Transposed tensor should not be contiguous");
    assert(b.node.data.isContiguous(), "b should be contiguous");
    assert(aT.strides == [1, 3], "aT strides should be [1, 3]");
    assert(b.node.data.strides == [2, 1], "b strides should be [2, 1]");
    
    
    // Add: aT + b
    // aT = [[1, 4], [2, 5], [3, 6]]
    // b  = [[10, 20], [30, 40], [50, 60]]
    // Expected: [[11, 24], [32, 45], [53, 66]]
    // In row-major: [11, 24, 32, 45, 53, 66]
    backend.add(c.node.data, aT, b.node.data);
    
    auto result = builder.download(c);
    
    assert(result[0] == 11.0f, "Expected 1+10=11");
    assert(result[1] == 24.0f, "Expected 4+20=24");
    assert(result[2] == 32.0f, "Expected 2+30=32");
    assert(result[3] == 45.0f, "Expected 5+40=45");
    assert(result[4] == 53.0f, "Expected 3+50=53");
    assert(result[5] == 66.0f, "Expected 6+60=66");
    
    // No need to free - backend manages buffers
}
