import { formMethodOf, isInsideEffect, isOptionTrue, signatureOf } from "./react-hook-form.mjs";

const rule = {
  meta: {
    type: "problem",
    hasSuggestions: true,
    docs: {
      description:
        "Require `shouldDirty: true` on React Hook Form's setValue. Edit forms send only dirtyFields, so a write without it is never saved.",
    },
    schema: [],
    messages: {
      missing:
        "This write is not marked dirty, so a form that saves dirtyFields drops it. Pass `{ shouldDirty: true }` for an edit. To load saved data, use the `values` option of useForm. To discard edits, use `reset()`.",
      setValues:
        "`setValues` never marks unmounted fields dirty, even with `shouldDirty: true`. Call `setValue(name, value, { shouldDirty: true })` for each field.",
      retyped:
        "Giving `setValue` another type hides writes that miss `shouldDirty: true`. Keep the type `UseFormSetValue`, or pass a function that calls `setValue(name, value, { shouldDirty: true })`.",
      addOption: "Add `{ shouldDirty: true }` if this write is an edit to save.",
    },
  },
  create(context) {
    const { sourceCode } = context;
    if (!/setValue/i.test(sourceCode.text)) return {};
    const { program, esTreeNodeToTSNodeMap } = sourceCode.parserServices;
    const checker = program.getTypeChecker();
    const toTs = (node) => esTreeNodeToTSNodeMap.get(node);
    const methodAt = (node) => formMethodOf(signatureOf(checker, checker.getTypeAtLocation(toTs(node))));

    const checkRetyped = (node) => {
      if (node.parent.type === "CallExpression" && node.parent.callee === node) return;
      const expected = checker.getContextualType(toTs(node));
      if (!expected || methodAt(node) !== "setValue") return;
      const signature = signatureOf(checker, expected);
      const isRetyped = signature ? formMethodOf(signature) === null : checker.typeToString(expected) === "any";
      if (isRetyped) context.report({ node, messageId: "retyped" });
    };

    return {
      CallExpression(node) {
        const method = methodAt(node.callee);
        if ((method !== "setValue" && method !== "setValues") || isInsideEffect(node)) return;
        if (method === "setValues") return context.report({ node, messageId: "setValues" });
        const [, value, options] = node.arguments;
        if (isOptionTrue(checker, options && toTs(options), "shouldDirty")) return;
        const canSuggest = value !== undefined && options === undefined && value.type !== "SpreadElement";
        const fix = (fixer) => fixer.insertTextAfter(value, ", { shouldDirty: true }");
        context.report({ node, messageId: "missing", suggest: canSuggest ? [{ messageId: "addOption", fix }] : [] });
      },
      "MemberExpression[property.name='setValue']": checkRetyped,
      "Identifier[name=/setValue/i]"(node) {
        if (node.parent.type !== "MemberExpression") checkRetyped(node);
      },
    };
  },
};

export default rule;
