# The definitions of a main-suite test file without its test sets: the helpers (exact solutions, references, the
# checks of an order, shared problems) that an extended file shares with the main file whose test sets it
# continues. Every top-level expression of the file but its `@testset`s, and but the assignments to the names in
# `skip` (the main file's shared box codes), is evaluated in `mod`.
function include_definitions(path::AbstractString, mod::Module=@__MODULE__; skip=())
    for ex in Meta.parseall(read(path, String); filename=path).args
        ex isa Expr && ex.head === :macrocall && ex.args[1] === Symbol("@testset") && continue
        ex isa Expr && ex.head === :(=) && ex.args[1] in skip && continue
        Core.eval(mod, ex)
    end
    return nothing
end
