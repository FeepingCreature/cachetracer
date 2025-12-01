/**
 * Generic string template processor.
 * 
 * A minimal, flexible template system where all logic lives in D callbacks,
 * not in the template syntax. Useful for code generation, shader generation,
 * configuration files, or any structured text output.
 * 
 * Syntax: %{name content%}
 * - Finds callback by 'name', passes 'content' and current callbacks
 * - Callback returns replacement string
 * - Callbacks can recursively process content with modified callback sets
 * 
 * Example:
 *   auto result = "Hello %{name%}!".processTemplate(["name": val("World")]);
 *   // result == "Hello World!"
 * 
 * See MVPGRAD_README.md for full documentation and examples.
 */
module templateutil;

import std.algorithm : all, count, countUntil, filter, findSplit, map, minElement, startsWith, strip, until;
import std.array : appender;
import std.conv : to;
import std.range : drop, retro;
import std.string : chomp, empty, join, split, strip;

version (unittest) import dshould;

/// Callback receives content and current callbacks, returns replacement string.
alias Callback = string delegate(string content, Callbacks callbacks);
// Helper to break type cycle
struct Callbacks
{
    Callback[string] callbacks;
    alias this = callbacks;
}

/**
 * Process a template string, replacing %{name content%} with callback results.
 * 
 * Handles nested %{ %} by tracking depth.
 */
string processTemplate(string template_, Callback[string] callbacks)
{
    auto result = appender!string;
    string remaining = template_;
    
    while (true)
    {
        // Find next %{
        auto split = remaining.findSplit("%{");
        string before = split[0];
        
        if (split[1].empty)
        {
            result ~= before;
            break;
        }
        
        // Check if %{ is at line start (only whitespace before it on this line)
        // If so, absorb that leading whitespace (will be prepended to content)
        auto lastNewline = before.retro.countUntil('\n');
        if (lastNewline < 0)
            lastNewline = before.length;  // No newline found, check from start
        
        string linePrefix = before[$ - lastNewline .. $];
        string absorbedPrefix = "";
        if (linePrefix.all!(c => c == ' ' || c == '\t'))
        {
            // Absorb the leading whitespace - don't include it in output
            result ~= before[0 .. $ - lastNewline];
            absorbedPrefix = linePrefix;
        }
        else
        {
            result ~= before;
        }
        
        remaining = split[2];
        
        // Skip leading whitespace and extract callback name
        while (!remaining.empty && remaining[0] == ' ')
            remaining = remaining[1 .. $];
        
        auto nameEnd = remaining.countUntil!(c => c == ' ' || c == '%' || c == '}');
        if (nameEnd < 0) nameEnd = remaining.length;
        
        string name = remaining[0 .. nameEnd];
        remaining = remaining[nameEnd .. $];
        
        // Skip space after name
        if (!remaining.empty && remaining[0] == ' ')
            remaining = remaining[1 .. $];
        
        // Find matching %} with depth tracking for nested templates
        int depth = 1;
        size_t pos = 0;
        while (depth > 0)
        {
            auto idx = remaining[pos .. $].countUntil("%{", "%}");
            if (idx < 0)
                break;
            
            pos += idx;
            if (remaining[pos .. $].startsWith("%{"))
            {
                depth++;
                pos += 2;
            }
            else  // Must be %}
            {
                depth--;
                if (depth == 0) break;
                pos += 2;
            }
        }
        
        string content = remaining[0 .. pos];
        remaining = remaining[pos + 2 .. $];
        
        // If %} is followed by a newline, absorb it (will be appended to content)
        string absorbedSuffix = "";
        if (!remaining.empty && remaining[0] == '\n')
        {
            absorbedSuffix = "\n";
            remaining = remaining[1 .. $];
        }
        
        if (name !in callbacks)
            throw new Exception("Unknown template callback: '" ~ name ~ "'");
        
        // Pass content with absorbed prefix and suffix to callback
        result ~= callbacks[name](absorbedPrefix ~ content ~ absorbedSuffix, Callbacks(callbacks));
    }
    
    return result.data;
}

// ============================================================================
// Helper functions
// ============================================================================

/**
 * Merge two callback maps, with additions overwriting base.
 * Useful for extending callbacks in loops.
 * 
 * Example:
 *   auto newCb = callbacks.merge(["i": val(idx), "is_last": when(idx == last)]);
 */
Callback[string] merge(Callbacks base, Callback[string] additions)
{
    Callback[string] result;
    foreach (k, v; base)
        result[k] = v;
    foreach (k, v; additions)
        result[k] = v;
    return result;
}

/// ditto - also works with plain AA as base
Callback[string] merge(Callback[string] base, Callback[string] additions)
{
    Callback[string] result;
    foreach (k, v; base)
        result[k] = v;
    foreach (k, v; additions)
        result[k] = v;
    return result;
}

/**
 * Remove leading indentation from a multi-line string.
 * Finds the minimum indentation across all non-empty lines and removes it.
 * Also strips leading/trailing empty lines.
 * 
 * Useful for writing shader templates inline with proper indentation.
 */
string dedent(string text)
{
    const lines = text.chomp.split("\n");
    const prefixLength = lines
        .filter!(line => !line.strip.empty)
        .map!(line => line.until!(c => c != ' ').count)
        .minElement(size_t.max);
    return lines
        .strip!(line => line.strip.empty)
        .map!(line => line.drop(prefixLength))
        .join("\n");
}

// ============================================================================
// Callback factory functions
// ============================================================================

/**
 * Create a value callback that ignores content and returns a fixed value.
 */
Callback val(T)(T value)
{
    string s = value.to!string;
    return (string _, Callbacks __) => s;
}

/**
 * Create a loop callback.
 * Iterates from start to end (exclusive), recursing with varName bound to current index.
 */
Callback loop(string varName, size_t start, size_t end)
{
    return (string content, Callbacks callbacks) {
        auto result = appender!string;
        foreach (idx; start .. end)
        {
            auto newCb = callbacks.merge([varName: val(idx)]);
            result ~= processTemplate(content, newCb);
        }
        return result.data;
    };
}

/**
 * Create a conditional callback.
 * If condition is true, processes content; otherwise returns empty string.
 */
Callback when(bool condition)
{
    return (string content, Callbacks callbacks) {
        if (condition)
            return processTemplate(content, callbacks);
        return "";
    };
}

/**
 * Create a skip callback for use inside loops.
 * If condition is true for current index, skips (returns empty); otherwise processes content.
 * 
 * Usage: Create a lambda that captures the current skip condition.
 */
Callback skipWhen(bool condition)
{
    return (string content, Callbacks callbacks) {
        if (condition)
            return "";
        return processTemplate(content, callbacks);
    };
}

// ============================================================================
// Unit tests
// ============================================================================

@("merge combines callbacks")
unittest
{
    Callback[string] base = ["a": val(1), "b": val(2)];
    auto merged = base.merge(["b": val(20), "c": val(3)]);
    
    assert(merged["a"]("", Callbacks.init) == "1");
    assert(merged["b"]("", Callbacks.init) == "20");  // overwritten
    assert(merged["c"]("", Callbacks.init) == "3");
}

@("dedent removes common indentation")
unittest
{
    auto result = dedent("
        line1
        line2
            indented
        line3
    ");
    assert(result == "line1\nline2\n    indented\nline3", "Got: " ~ result);
}

@("dedent handles already unindented")
unittest
{
    auto result = dedent("line1\nline2");
    assert(result == "line1\nline2", "Got: " ~ result);
}

@("Simple substitution")
unittest
{
    auto result = "uniform uint dim%{i%};".processTemplate([
        "i": val(3)
    ]);
    
    result.should.be("uniform uint dim3;");
}

@("Loop with substitution")
unittest
{
    auto result = q{
        %{loop uniform uint dim%{i%};
        %}
    }.dedent.processTemplate([
        "loop": loop("i", 0, 3)
    ]).strip;
    
    result.should.be(q{
        uniform uint dim0;
        uniform uint dim1;
        uniform uint dim2;
    }.dedent);
}

@("Nested loops")
unittest
{
    auto result = q{
        %{outer [%{i%}: %{inner %{j%}%}]
        %}
    }.dedent.processTemplate([
        "outer": loop("i", 0, 2),
        "inner": loop("j", 0, 2)
    ]).strip;
    
    result.should.be(q{
        [0: 01]
        [1: 01]
    }.dedent);
}

@("Conditional")
unittest
{
    "A%{cond B%}C".processTemplate(["cond": when(true)]).should.be("ABC");
    "A%{cond B%}C".processTemplate(["cond": when(false)]).should.be("AC");
}

@("Complex shader-like template")
unittest
{
    size_t rank = 3;
    
    auto result = q{
        // Uniforms
        %{for_dims_1 uniform uint dim%{d%};%}

        // Strides
        %{for_dims uniform uint stride%{d%};%}
    }.processTemplate([
        "rank": val(rank),
        "for_dims": loop("d", 0, rank),
        "for_dims_1": loop("d", 1, rank),
    ]).dedent;
    
    result.should.be(q{
        // Uniforms
        uniform uint dim1;
        uniform uint dim2;

        // Strides
        uniform uint stride0;
        uniform uint stride1;
        uniform uint stride2;
    }.dedent);
}

@("Line-owning tags absorb whitespace and newlines")
unittest
{
    auto result = q{
        code
            %{loop item%{i%};%}
        more
    }.dedent.processTemplate([
        "loop": loop("i", 0, 3)
    ]);
    
    result.should.be(q{
        code
            item0;
            item1;
            item2;
        more
    }.dedent);
}

@("Inline tags don't absorb")
unittest
{
    auto result = "x%{v%}y".processTemplate(["v": val(42)]);
    result.should.be("x42y");
}

@("Skip in loop with closure")
unittest
{
    size_t rank = 3;
    size_t axis = 1;
    
    // Create a loop that skips when d == axis
    auto skipLoop = (string content, Callbacks callbacks) {
        auto result = appender!string;
        foreach (d; 0 .. rank)
        {
            if (d == axis) continue;  // Skip axis
            result ~= processTemplate(content, callbacks.merge(["d": val(d)]));
        }
        return result.data;
    };
    
    auto result = "%{for_skip dim%{d%} %}".processTemplate([
        "for_skip": skipLoop
    ]);
    
    result.should.be("dim0 dim2 ");
}
