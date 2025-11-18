/**
 * Integration tests for TinyGrad-D.
 * 
 * These tests verify that different components work together correctly.
 */
module tests.integration;

import std.stdio;
import builder;
import backend;
import symbolic;

/**
 * Test that non-contiguous tensors (after transpose) are handled correctly.
 * 
 * This test creates a 2x3 matrix, transposes it (making it non-contiguous),
 * and then tries to add two transposed matrices. The current implementation
 * will fail because it assumes contiguous layout.
 */
unittest
{
    writeln("Testing stride handling with transposed matrices...");
    
    auto builder = TypedBuilder(new CPUBackend());
    
    // Create a 2x3 matrix
    auto a = builder.allocate!(float, value!2, value!3)([2, 3]);
    auto b = builder.allocate!(float, value!2, value!3)([2, 3]);
    auto c = builder.allocate!(float, value!2, value!3)([2, 3]);
    
    // Fill with data: a = [[1, 2, 3], [4, 5, 6]]
    builder.upload(a, [1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f]);
    builder.upload(b, [10.0f, 20.0f, 30.0f, 40.0f, 50.0f, 60.0f]);
    
    // Transpose using backend.permute
    auto aT = builder.backend.permute(a.view, [1, 0]);
    auto bT = builder.backend.permute(b.view, [1, 0]);
    auto cT = builder.backend.permute(c.view, [1, 0]);
    
    // aT is now [[1, 4], [2, 5], [3, 6]] (non-contiguous!)
    // bT is now [[10, 40], [20, 50], [30, 60]] (non-contiguous!)
    
    assert(!aT.isContiguous(), "Transposed tensor should not be contiguous");
    assert(!bT.isContiguous(), "Transposed tensor should not be contiguous");
    assert(aT.strides == [1, 3], "Transposed strides should be [1, 3]");
    
    // Add transposed matrices
    // This currently fails because add() assumes contiguous layout
    builder.backend.add(cT, aT, bT);
    
    auto result = builder.download(c);
    
    // Expected result (in original layout): [[11, 22, 33], [44, 55, 66]]
    // Which is: [11, 22, 33, 44, 55, 66]
    writeln("  Result: ", result);
    writeln("  Expected: [11, 22, 33, 44, 55, 66]");
    
    assert(result[0] == 11.0f, "Expected 1+10=11");
    assert(result[1] == 22.0f, "Expected 2+20=22");
    assert(result[2] == 33.0f, "Expected 3+30=33");
    assert(result[3] == 44.0f, "Expected 4+40=44");
    assert(result[4] == 55.0f, "Expected 5+50=55");
    assert(result[5] == 66.0f, "Expected 6+60=66");
    
    writeln("  ✓ Stride handling test passed!");
    
    builder.free(a);
    builder.free(b);
    builder.free(c);
}
