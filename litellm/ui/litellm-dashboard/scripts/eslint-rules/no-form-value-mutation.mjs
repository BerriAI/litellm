import ts from "typescript";
import { signatureOf, typeAliasOf } from "./react-hook-form.mjs";

const READERS = new Set(["UseFormGetValues", "UseFormWatch"]);
const MUTATORS = /^(push|pop|shift|unshift|splice|sort|reverse|fill|copyWithin)$/;
const ITEM_GETTERS = /^(find|findLast|at)$/;

const isFieldValue = (checker, owner, name) =>
  name === "value" && checker.getTypeAtLocation(owner).getProperty("onChange") !== undefined;

const isFormRead = (checker, call) => {
  const declaration = signatureOf(checker, checker.getTypeAtLocation(call.expression));
  return READERS.has(typeAliasOf(declaration)) || declaration?.name?.text === "useWatch";
};

const isFormValue = (checker, node) => {
  if (ts.isBinaryExpression(node)) return isFormValue(checker, node.left);
  if (ts.isCallExpression(node)) {
    const { expression } = node;
    const isItem = ts.isPropertyAccessExpression(expression) && ITEM_GETTERS.test(expression.name.text);
    return isFormRead(checker, node) || (isItem && isFormValue(checker, expression.expression));
  }
  if (ts.isIdentifier(node)) {
    const declaration = checker.getSymbolAtLocation(node)?.valueDeclaration;
    if (!declaration) return false;
    if (ts.isBindingElement(declaration)) {
      const { propertyName, name, parent } = declaration;
      if (isFieldValue(checker, parent, (propertyName ?? name).text)) return true;
    }
    const source = ts.isBindingElement(declaration) ? ts.walkUpBindingElementsAndPatterns(declaration) : declaration;
    return ts.isVariableDeclaration(source) && !!source.initializer && isFormValue(checker, source.initializer);
  }
  if (ts.isPropertyAccessExpression(node) && isFieldValue(checker, node.expression, node.name.text)) return true;
  return node.expression !== undefined && isFormValue(checker, node.expression);
};

const rule = {
  meta: {
    type: "problem",
    docs: {
      description:
        "Disallow changing React Hook Form values, or the `value` a widget gets next to `onChange`, in place. The form cannot see the change, so dirtyFields misses it, even when the same array is then passed to onChange.",
    },
    schema: [],
    messages: {
      mutation:
        "This changes a form value in place, so the edit is not marked dirty and is never saved. Build a new value, like `[...list, item]`, and pass it to `field.onChange` or `setValue(name, value, { shouldDirty: true })`.",
    },
  },
  create(context) {
    const { program, esTreeNodeToTSNodeMap } = context.sourceCode.parserServices;
    const checker = program.getTypeChecker();
    const check = (node, target) => {
      if (isFormValue(checker, esTreeNodeToTSNodeMap.get(target))) context.report({ node, messageId: "mutation" });
    };
    return {
      "CallExpression[callee.type='MemberExpression']"(node) {
        const { object, property } = node.callee;
        if (MUTATORS.test(property.name)) check(node, object);
        if (object.name === "Object" && property.name === "assign" && node.arguments[0]) check(node, node.arguments[0]);
      },
      "AssignmentExpression[left.type='MemberExpression']": (node) => check(node, node.left.object),
      ":matches(UpdateExpression, UnaryExpression[operator='delete'])[argument.type='MemberExpression']": (node) =>
        check(node, node.argument.object),
    };
  },
};

export default rule;
