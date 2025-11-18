/**
 * Evaluator - Active execution engine for OpGraph.
 * 
 * The Evaluator owns execution state and manages graph traversal.
 * It's responsible for:
 * - Executing forward pass with caching
 * - Executing backward pass with gradient accumulation
 * - Managing temporary buffer allocation
 * - Topological ordering of operations
 * 
 * KEY PRINCIPLES:
 * - OpGraph is passive structure (just data)
 * - Evaluator is active (handles execution)
 * - All execution state is temporary (only valid during forward/backward)
 * - Gradient accumulation is automatic for nodes with multiple consumers
 */
module evaluator;

import backend;
import opgraph;
import std.stdio;

/**
 * Evaluator - Executes computation graphs.
 * 
 * Usage:
 *   auto evaluator = new Evaluator(backend, rootNode);
 *   auto result = evaluator.materialize();  // Forward pass
 *   evaluator.backward();                    // Backward pass
 */
class Evaluator
{
    Backend backend;
    OpNode root;
    
    // Temporary caches (only valid during forward/backward)
    private TensorView[OpNode] forwardCache;
    private TensorView[][OpNode] savedInputsCache;
    private TensorView[OpNode] savedOutputCache;
    private TensorView[OpNode] gradientCache;
    
    this(Backend backend, OpNode root)
    {
        this.backend = backend;
        this.root = root;
    }
    
    /**
     * Execute forward pass and return result.
     * Clears caches and evaluates the graph from scratch.
     */
    TensorView materialize()
    {
        forwardCache.clear();
        savedInputsCache.clear();
        savedOutputCache.clear();
        
        auto result = evaluateForward(root);
        
        // Force materialization of the result
        backend.materialize(result);
        
        return result;
    }
    
    /**
     * Execute backward pass, accumulating gradients into parameters.
     * Must be called after materialize().
     */
    void backward()
    {
        assert(root in forwardCache, "Must call materialize() before backward()");
        
        gradientCache.clear();
        
        // Initialize root gradient to 1.0
        auto rootOutput = forwardCache[root];
        auto rootGradBuffer = backend.allocate(rootOutput.totalSize() * rootOutput.elementSize);
        auto rootGrad = TensorView(
            rootGradBuffer,
            rootOutput.dims,
            rootOutput.strides,
            0,
            rootOutput.elementSize
        );
        
        // Fill entire buffer with 1.0
        float[] ones = new float[rootOutput.totalSize()];
        ones[] = 1.0f;
        backend.upload(rootGradBuffer, cast(const ubyte[])ones);
        gradientCache[root] = rootGrad;
        
        // Traverse in reverse topological order
        auto order = topologicalOrder(root);
        foreach_reverse (node; order)
        {
            // Skip leaf nodes (parameters) - they don't backprop to inputs
            if (cast(ParameterNode)node)
                continue;
            
            // Get gradient w.r.t. this node's output
            if (node !in gradientCache)
                continue;  // No gradient flowing through this node
            
            auto gradOutput = gradientCache[node];
            
            // Allocate gradient buffers for inputs
            TensorView[] gradInputs = new TensorView[node.inputs.length];
            foreach (i, input; node.inputs)
            {
                auto inputValue = forwardCache[input];
                auto gradBuffer = backend.allocate(inputValue.totalSize() * inputValue.elementSize);
                gradInputs[i] = TensorView(
                    gradBuffer,
                    inputValue.dims,
                    inputValue.strides,
                    0,
                    inputValue.elementSize
                );
            }
            
            // Get saved data for backward
            TensorView[] savedData;
            if (node.needsSavedInputs())
            {
                savedData = savedInputsCache[node];
            }
            else if (node.needsSavedOutput())
            {
                savedData = [savedOutputCache[node]];
            }
            
            // Compute gradients
            node.backward(backend, gradInputs, gradOutput, savedData);
            
            // Accumulate into input gradients
            foreach (i, input; node.inputs)
            {
                if (auto param = cast(ParameterNode)input)
                {
                    // Accumulate into parameter's persistent gradient buffer
                    // First, check if grad buffer is initialized
                    if (param.grad.buffer.id == 0)
                    {
                        // Not initialized - just copy
                        backend.copy(param.grad, gradInputs[i]);
                    }
                    else
                    {
                        // Already has gradient - accumulate
                        auto temp = backend.allocate(param.grad.totalSize() * param.grad.elementSize);
                        auto tempView = TensorView(
                            temp,
                            param.grad.dims,
                            param.grad.strides,
                            0,
                            param.grad.elementSize
                        );
                        backend.add(tempView, param.grad, gradInputs[i]);
                        backend.copy(param.grad, tempView);
                        backend.free(temp);
                    }
                }
                else
                {
                    // Intermediate node - accumulate in cache
                    if (input in gradientCache)
                    {
                        // Already has gradient - accumulate
                        auto temp = backend.allocate(gradInputs[i].totalSize() * gradInputs[i].elementSize);
                        auto tempView = TensorView(
                            temp,
                            gradInputs[i].dims,
                            gradInputs[i].strides,
                            0,
                            gradInputs[i].elementSize
                        );
                        backend.add(tempView, gradientCache[input], gradInputs[i]);
                        
                        // Free old gradient and replace with accumulated one
                        backend.free(gradientCache[input].buffer);
                        gradientCache[input] = tempView;
                    }
                    else
                    {
                        // First gradient for this node
                        gradientCache[input] = gradInputs[i];
                    }
                }
            }
        }
    }
    
    /**
     * Evaluate forward pass for a single node (recursive with caching).
     */
    private TensorView evaluateForward(OpNode node)
    {
        // Check cache
        if (node in forwardCache)
            return forwardCache[node];
        
        TensorView result;
        
        if (auto param = cast(ParameterNode)node)
        {
            // Parameter - just return its data
            result = param.data;
        }
        else
        {
            // Evaluate inputs first
            TensorView[] inputValues = new TensorView[node.inputs.length];
            foreach (i, input; node.inputs)
            {
                inputValues[i] = evaluateForward(input);
            }
            
            // Allocate output buffer
            // For now, assume output has same shape as first input
            // TODO: Proper shape inference
            auto outputBuffer = backend.allocate(inputValues[0].totalSize() * inputValues[0].elementSize);
            result = TensorView(
                outputBuffer,
                inputValues[0].dims,
                inputValues[0].strides,
                0,
                inputValues[0].elementSize
            );
            
            // Execute operation
            node.forward(backend, result, inputValues);
            
            // Save data for backward if needed
            if (node.needsSavedInputs())
            {
                savedInputsCache[node] = inputValues;
            }
            if (node.needsSavedOutput())
            {
                savedOutputCache[node] = result;
            }
        }
        
        forwardCache[node] = result;
        return result;
    }
    
    /**
     * Compute topological ordering of nodes (DFS-based).
     */
    private static OpNode[] topologicalOrder(OpNode root)
    {
        OpNode[] result;
        bool[OpNode] visited;
        
        void visit(OpNode node)
        {
            if (node in visited)
                return;
            visited[node] = true;
            
            foreach (input; node.inputs)
                visit(input);
            
            result ~= node;
        }
        
        visit(root);
        return result;
    }
}

// Unit tests
unittest
{
    import std.stdio;
    import dshould;
    
    writeln("Testing Evaluator...");
    
    auto backend = new CPUBackend();
    
    // Test simple forward pass: a + b
    {
        writeln("  Testing forward pass (a + b)...");
        
        // Create parameter nodes
        auto aBuffer = backend.allocate(5 * float.sizeof);
        auto aGradBuffer = backend.allocate(5 * float.sizeof);
        auto aView = TensorView(aBuffer, [5UL].idup, [1UL].idup, 0, float.sizeof);
        auto aGradView = TensorView(aGradBuffer, [5UL].idup, [1UL].idup, 0, float.sizeof);
        backend.uploadFloats(aBuffer, [1.0f, 2.0f, 3.0f, 4.0f, 5.0f]);
        backend.zero(aGradView);
        auto a = new ParameterNode(aView, aGradView);
        
        auto bBuffer = backend.allocate(5 * float.sizeof);
        auto bGradBuffer = backend.allocate(5 * float.sizeof);
        auto bView = TensorView(bBuffer, [5UL].idup, [1UL].idup, 0, float.sizeof);
        auto bGradView = TensorView(bGradBuffer, [5UL].idup, [1UL].idup, 0, float.sizeof);
        backend.uploadFloats(bBuffer, [10.0f, 20.0f, 30.0f, 40.0f, 50.0f]);
        backend.zero(bGradView);
        auto b = new ParameterNode(bView, bGradView);
        
        // Create add node
        auto add = new AddNode();
        add.inputs = [a, b];
        
        // Evaluate
        auto evaluator = new Evaluator(backend, add);
        auto result = evaluator.materialize();
        
        auto resultData = cast(float[])backend.download(result.buffer, 5 * float.sizeof);
        resultData.should.equal([11.0f, 22.0f, 33.0f, 44.0f, 55.0f]);
        
        writeln("    ✓ Forward pass works!");
    }
    
    // Test backward pass: gradient of (a + b)
    {
        writeln("  Testing backward pass (a + b)...");
        
        // Create parameter nodes
        auto aBuffer = backend.allocate(5 * float.sizeof);
        auto aGradBuffer = backend.allocate(5 * float.sizeof);
        auto aView = TensorView(aBuffer, [5UL].idup, [1UL].idup, 0, float.sizeof);
        auto aGradView = TensorView(aGradBuffer, [5UL].idup, [1UL].idup, 0, float.sizeof);
        backend.uploadFloats(aBuffer, [1.0f, 2.0f, 3.0f, 4.0f, 5.0f]);
        backend.zero(aGradView);
        auto a = new ParameterNode(aView, aGradView);
        
        auto bBuffer = backend.allocate(5 * float.sizeof);
        auto bGradBuffer = backend.allocate(5 * float.sizeof);
        auto bView = TensorView(bBuffer, [5UL].idup, [1UL].idup, 0, float.sizeof);
        auto bGradView = TensorView(bGradBuffer, [5UL].idup, [1UL].idup, 0, float.sizeof);
        backend.uploadFloats(bBuffer, [10.0f, 20.0f, 30.0f, 40.0f, 50.0f]);
        backend.zero(bGradView);
        auto b = new ParameterNode(bView, bGradView);
        
        // Create add node
        auto add = new AddNode();
        add.inputs = [a, b];
        
        // Forward + backward
        auto evaluator = new Evaluator(backend, add);
        evaluator.materialize();
        evaluator.backward();
        
        // Check gradients (should be 1.0 for both inputs)
        auto aGrad = cast(float[])backend.download(aGradBuffer, 5 * float.sizeof);
        auto bGrad = cast(float[])backend.download(bGradBuffer, 5 * float.sizeof);
        
        aGrad.should.equal([1.0f, 1.0f, 1.0f, 1.0f, 1.0f]);
        bGrad.should.equal([1.0f, 1.0f, 1.0f, 1.0f, 1.0f]);
        
        writeln("    ✓ Backward pass works!");
    }
    
    // Test chain: (a * b) + c
    {
        writeln("  Testing chain: (a * b) + c...");
        
        // Create parameters
        auto aBuffer = backend.allocate(3 * float.sizeof);
        auto aGradBuffer = backend.allocate(3 * float.sizeof);
        auto aView = TensorView(aBuffer, [3UL].idup, [1UL].idup, 0, float.sizeof);
        auto aGradView = TensorView(aGradBuffer, [3UL].idup, [1UL].idup, 0, float.sizeof);
        backend.uploadFloats(aBuffer, [2.0f, 3.0f, 4.0f]);
        backend.zero(aGradView);
        auto a = new ParameterNode(aView, aGradView);
        
        auto bBuffer = backend.allocate(3 * float.sizeof);
        auto bGradBuffer = backend.allocate(3 * float.sizeof);
        auto bView = TensorView(bBuffer, [3UL].idup, [1UL].idup, 0, float.sizeof);
        auto bGradView = TensorView(bGradBuffer, [3UL].idup, [1UL].idup, 0, float.sizeof);
        backend.uploadFloats(bBuffer, [5.0f, 6.0f, 7.0f]);
        backend.zero(bGradView);
        auto b = new ParameterNode(bView, bGradView);
        
        auto cBuffer = backend.allocate(3 * float.sizeof);
        auto cGradBuffer = backend.allocate(3 * float.sizeof);
        auto cView = TensorView(cBuffer, [3UL].idup, [1UL].idup, 0, float.sizeof);
        auto cGradView = TensorView(cGradBuffer, [3UL].idup, [1UL].idup, 0, float.sizeof);
        backend.uploadFloats(cBuffer, [1.0f, 1.0f, 1.0f]);
        backend.zero(cGradView);
        auto c = new ParameterNode(cView, cGradView);
        
        // Build graph: (a * b) + c
        auto mul = new MulNode();
        mul.inputs = [a, b];
        
        auto add = new AddNode();
        add.inputs = [mul, c];
        
        // Forward
        auto evaluator = new Evaluator(backend, add);
        auto result = evaluator.materialize();
        
        auto resultData = cast(float[])backend.download(result.buffer, 3 * float.sizeof);
        // (2*5)+1=11, (3*6)+1=19, (4*7)+1=29
        resultData.should.equal([11.0f, 19.0f, 29.0f]);
        
        // Backward
        evaluator.backward();
        
        // Check gradients
        // d/da = b = [5, 6, 7]
        // d/db = a = [2, 3, 4]
        // d/dc = 1 = [1, 1, 1]
        auto aGrad = cast(float[])backend.download(aGradBuffer, 3 * float.sizeof);
        auto bGrad = cast(float[])backend.download(bGradBuffer, 3 * float.sizeof);
        auto cGrad = cast(float[])backend.download(cGradBuffer, 3 * float.sizeof);
        
        aGrad.should.equal([5.0f, 6.0f, 7.0f]);
        bGrad.should.equal([2.0f, 3.0f, 4.0f]);
        cGrad.should.equal([1.0f, 1.0f, 1.0f]);
        
        writeln("    ✓ Chain backward works!");
    }
    
    writeln("  ✓ All Evaluator tests passed!");
}
