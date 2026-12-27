import ts from "typescript";
import { formMethodOf, isEffect, isOptionTrue, isTypedByAnotherLibrary, signatureOf } from "./react-hook-form.mjs";

const CHANGE_HANDLER = /^on(Value)?Change$/;

const childrenOf = (node) => {
  const children = [];
  ts.forEachChild(node, (child) => void children.push(child));
  return children;
};

const callOf = (identifier) => {
  const callee = ts.isPropertyAccessExpression(identifier.parent) ? identifier.parent : identifier;
  return ts.isCallExpression(callee.parent) && callee.parent.expression === callee ? callee.parent : null;
};

const findWrites = (checker, root, visited = new Set()) => {
  const methodAt = (identifier) => {
    const declaration = signatureOf(checker, checker.getTypeAtLocation(identifier));
    const call = callOf(identifier);
    const method = formMethodOf(declaration);
    if (method === "reset" && isOptionTrue(checker, call?.arguments[1], "keepDirtyValues")) return null;
    if (method !== null) return method;
    const isFieldHandler = CHANGE_HANDLER.test(identifier.text) && !isTypedByAnotherLibrary(declaration);
    if (call && isFieldHandler) return identifier.text;
    const isDefinedHere = declaration && ts.findAncestor(declaration, (node) => node === root);
    if (!declaration?.body || isDefinedHere || visited.has(declaration)) return null;
    visited.add(declaration);
    return findWrites(checker, declaration.body, visited)[0]?.method ?? null;
  };
  const visit = (node) => {
    if (ts.isTypeNode(node)) return [];
    if (!ts.isIdentifier(node)) return childrenOf(node).flatMap(visit);
    const method = methodAt(node);
    return method === null ? [] : [{ node, method }];
  };
  return visit(root);
};

const rule = {
  meta: {
    type: "problem",
    docs: {
      description:
        "Disallow writing React Hook Form values from an effect, directly or through the functions it calls. The write is either lost from dirtyFields or saved as an edit nobody made, and a rerun overwrites what the user typed.",
    },
    schema: [],
    messages: {
      write:
        "`{{method}}` in an effect cannot tell loaded data from an edit. Load data with the `values` option of useForm and `resetOptions: { keepDirtyValues: true }`, and make a dependent change in the event handler that causes it.",
      reset:
        "`reset` in an effect discards unsaved edits every time the effect reruns. Pass the record to the `values` option of useForm with `resetOptions: { keepDirtyValues: true }`.",
      values:
        "Without `resetOptions: { keepDirtyValues: true }`, new `values` discard unsaved edits every time the record is fetched again.",
    },
  },
  create(context) {
    const { sourceCode } = context;
    const { program, esTreeNodeToTSNodeMap, tsNodeToESTreeNodeMap } = sourceCode.parserServices;
    const checker = program.getTypeChecker();
    return {
      CallExpression(node) {
        if (!isEffect(node) || !node.arguments[0]) return;
        for (const write of findWrites(checker, esTreeNodeToTSNodeMap.get(node.arguments[0]))) {
          const messageId = write.method === "reset" ? "reset" : "write";
          context.report({ node: tsNodeToESTreeNodeMap.get(write.node), messageId, data: { method: write.method } });
        }
      },
      "CallExpression[callee.name=/^use\\w*Form$/] > ObjectExpression:not(:has(> Property[key.name='resetOptions'])) > Property[key.name='values']"(
        node,
      ) {
        context.report({ node, messageId: "values" });
      },
    };
  },
};

export default rule;
