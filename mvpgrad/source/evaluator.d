/**
 * Evaluator - Active execution engine for OpGraph.
 * Manages forward/backward passes with caching and gradient accumulation.
 */
module evaluator;

import backend;
import opgraph;
import std.stdio;
import std.datetime.stopwatch : StopWatch, AutoStart;
import std.process : environment;
import std.format : format;
import std.string : lastIndexOf;

/**
 * Per-node profiling information.
 */
private struct NodeProfile
{
    OpNode node;
    double timeMs;
    string opType;
}

class Evaluator
{
    Backend backend;
    OpNode root;
    
    // Temporary caches (only valid during forward/backward)
    private TensorView[OpNode] forwardCache;
    private TensorView[][OpNode] savedInputsCache;
    private TensorView[OpNode] savedOutputCache;
    private TensorView[OpNode] gradientCache;
    
    // Track all allocated buffers for cleanup
    private BufferID[] allocatedBuffers;
    
    // Performance profiling
    private NodeProfile[] profiles;
    
    this(Backend backend, OpNode root)
    {
        this.backend = backend;
        this.root = root;
    }
    
    /**
     * Free all allocated buffers from previous passes and clear caches.
     */
    public void cleanup()
    {
        foreach (buffer; allocatedBuffers)
        {
            backend.free(buffer);
        }
        allocatedBuffers.length = 0;
        
        forwardCache.clear();
        savedInputsCache.clear();
        savedOutputCache.clear();
        gradientCache.clear();
    }
    
    /**
     * Execute forward pass and return result.
     * Clears caches and evaluates the graph from scratch.
     */
    TensorView materialize()
    {
        // Clean up buffers from previous pass
        cleanup();
        
        // Clear profiles from previous pass
        profiles.length = 0;
        
        auto result = evaluateForward(root);
        
        // Force materialization of the result
        backend.materialize(result);
        
        // Dump profiling info if requested
        dumpDotFile();
        
        return result;
    }
    
    /**
     * Execute backward pass, accumulating gradients into parameters.
     * Must be called after materialize().
     */
    void backward()
    {
        assert(root in forwardCache, "Must call materialize() before backward()");
        
        // Note: Don't call cleanup() here - we need forwardCache from materialize()
        // Just clear gradientCache from previous backward() call
        gradientCache.clear();
        
        // Initialize root gradient to 1.0
        auto rootOutput = forwardCache[root];
        auto rootGradBuffer = backend.allocate(rootOutput.totalSize() * rootOutput.elementSize);
        allocatedBuffers ~= rootGradBuffer;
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
                allocatedBuffers ~= gradBuffer;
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
                    // Skip if this parameter doesn't require gradients
                    if (!param.requiresGrad)
                        continue;
                    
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
                        allocatedBuffers ~= temp;
                        auto tempView = TensorView(
                            temp,
                            param.grad.dims,
                            param.grad.strides,
                            0,
                            param.grad.elementSize
                        );
                        backend.add(tempView, param.grad, gradInputs[i]);
                        backend.copy(param.grad, tempView);
                        // Don't free temp here - it will be freed in cleanup()
                    }
                }
                else
                {
                    // Intermediate node - accumulate in cache
                    if (input in gradientCache)
                    {
                        // Already has gradient - accumulate
                        auto temp = backend.allocate(gradInputs[i].totalSize() * gradInputs[i].elementSize);
                        allocatedBuffers ~= temp;
                        auto tempView = TensorView(
                            temp,
                            gradInputs[i].dims,
                            gradInputs[i].strides,
                            0,
                            gradInputs[i].elementSize
                        );
                        backend.add(tempView, gradientCache[input], gradInputs[i]);
                        
                        // Replace with accumulated gradient (old one will be freed in cleanup)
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
        
        // Start timing
        auto sw = StopWatch(AutoStart.yes);
        
        if (auto param = cast(ParameterNode)node)
        {
            // Parameter - just return its data
            forwardCache[node] = param.data;
            
            // Record timing
            sw.stop();
            double timeMs = sw.peek().total!"usecs" / 1000.0;
            string opType = getOpTypeName(node);
            profiles ~= NodeProfile(node, timeMs, opType);
            
            return param.data;
        }

        // Evaluate inputs first
        TensorView[] inputValues = new TensorView[node.inputs.length];
        foreach (i, input; node.inputs)
        {
            inputValues[i] = evaluateForward(input);
        }

        // Allocate output buffer with correct shape
        auto outputDims = node.outputShape(inputValues);

        // Calculate strides
        size_t[] outputStrides = new size_t[outputDims.length];
        if (outputDims.length > 0)
        {
            outputStrides[$ - 1] = 1;
            foreach_reverse (i; 0 .. outputDims.length - 1)
                outputStrides[i] = outputStrides[i + 1] * outputDims[i + 1];
        }

        // Calculate total size
        size_t totalSize = 1;
        foreach (dim; outputDims)
            totalSize *= dim;

        auto outputBuffer = backend.allocate(totalSize * inputValues[0].elementSize);
        allocatedBuffers ~= outputBuffer;
        auto result = TensorView(
            outputBuffer,
            outputDims.idup,
            outputStrides.idup,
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
        
        forwardCache[node] = result;
        
        // Record timing
        sw.stop();
        double timeMs = sw.peek().total!"usecs" / 1000.0;
        string opType = getOpTypeName(node);
        profiles ~= NodeProfile(node, timeMs, opType);
        
        return result;
    }
    
    /**
     * Get human-readable operation type name.
     */
    private static string getOpTypeName(OpNode node)
    {
        string fullName = typeid(node).name;
        
        // Strip module prefix (e.g., "opgraph.AddNode" -> "AddNode")
        auto lastDot = fullName.lastIndexOf('.');
        if (lastDot >= 0)
            return fullName[lastDot + 1 .. $];
        
        return fullName;
    }
    
    /**
     * Dump profiling info to DOT file if MVPGRAD_PROFILE env var is set.
     * 
     * Set MVPGRAD_PROFILE=1 to enable profiling.
     * Set MVPGRAD_PROFILE_FILE to customize output filename (default: mvpgrad_profile.dot).
     * 
     * Example:
     *   MVPGRAD_PROFILE=1 MVPGRAD_PROFILE_FILE=profile.dot dub test
     *   dot -Tpng profile.dot -o profile.png
     */
    private void dumpDotFile()
    {
        if (environment.get("MVPGRAD_PROFILE") is null)
            return;
        
        string filename = environment.get("MVPGRAD_PROFILE_FILE", "mvpgrad_profile.dot");
        
        auto f = File(filename, "w");
        scope(exit) f.close();
        
        f.writeln("digraph ComputationGraph {");
        f.writeln("  rankdir=TB;");
        f.writeln("  node [shape=box, style=filled, fillcolor=lightblue];");
        f.writeln();
        
        // Assign IDs to each node
        size_t[OpNode] nodeIds;
        foreach (i, prof; profiles)
        {
            nodeIds[prof.node] = i;
        }
        
        // Write node definitions with timing info
        foreach (i, prof; profiles)
        {
            // Color-code by time (red for slow, green for fast)
            string color = "lightblue";
            if (prof.timeMs > 1.0)
                color = "salmon";
            else if (prof.timeMs > 0.1)
                color = "lightyellow";
            else
                color = "lightgreen";
            
            f.writefln(`  node%d [label="%s\n%.3f ms", fillcolor="%s"];`, 
                       i, prof.opType, prof.timeMs, color);
        }
        
        f.writeln();
        
        // Write edges (dependencies)
        foreach (i, prof; profiles)
        {
            foreach (input; prof.node.inputs)
            {
                if (input in nodeIds)
                {
                    f.writefln("  node%d -> node%d;", nodeIds[input], i);
                }
            }
        }
        
        f.writeln("}");
        
        writefln("Profiling data written to: %s", filename);
        writefln("Generate visualization with: dot -Tpng %s -o %s.png", filename, filename);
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

@("Evaluator forward pass (a + b)")
unittest
{
    import dshould;
    
    auto backend = new CPUBackend();
    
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
}

@("Evaluator backward pass (a + b)")
unittest
{
    import dshould;
    
    auto backend = new CPUBackend();
    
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
}

@("Evaluator chain: (a * b) + c")
unittest
{
    import dshould;
    
    auto backend = new CPUBackend();
    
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
}
