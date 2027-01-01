import ts from "typescript";

const PACKAGE_PATH = "/node_modules/react-hook-form/";
const METHOD_BY_TYPE = new Map([
  ["UseFormSetValue", "setValue"],
  ["UseFormSetValues", "setValues"],
  ["UseFormReset", "reset"],
  ["UseFormResetField", "resetField"],
  ["UseFormResetDefaultValues", "resetDefaultValues"],
  ["UseFormUnregister", "unregister"],
  ["UseFieldArrayAppend", "append"],
  ["UseFieldArrayPrepend", "prepend"],
  ["UseFieldArrayInsert", "insert"],
  ["UseFieldArrayUpdate", "update"],
  ["UseFieldArrayReplace", "replace"],
  ["UseFieldArrayRemove", "remove"],
]);
const EFFECT_HOOK = /^use\w*Effect$/;
const FUNCTION_TYPES = new Set(["ArrowFunctionExpression", "FunctionExpression", "FunctionDeclaration"]);

export const signatureOf = (checker, type) => checker.getNonNullableType(type).getCallSignatures()[0]?.declaration;

export const typeAliasOf = (declaration) => {
  if (!declaration?.getSourceFile().fileName.includes(PACKAGE_PATH)) return null;
  return ts.findAncestor(declaration, ts.isTypeAliasDeclaration)?.name.text ?? null;
};

/** A handler typed by another library, such as a table's page change, is not the handler of a form field. */
export const isTypedByAnotherLibrary = (declaration) => {
  const file = declaration?.getSourceFile().fileName ?? "";
  return file.includes("/node_modules/") && ![PACKAGE_PATH, "/@types/react/"].some((path) => file.includes(path));
};

export const formMethodOf = (declaration) => METHOD_BY_TYPE.get(typeAliasOf(declaration)) ?? null;

export const isOptionTrue = (checker, options, name) => {
  if (options === undefined) return false;
  const property = checker.getTypeAtLocation(options).getProperty(name);
  return property !== undefined && checker.typeToString(checker.getTypeOfSymbol(property)) === "true";
};

const calleeName = ({ callee }) => (callee.type === "MemberExpression" ? callee.property.name : callee.name);

export const isEffect = (node) => node.type === "CallExpression" && EFFECT_HOOK.test(calleeName(node) ?? "");

export const isInsideEffect = (node) => {
  if (!node.parent) return false;
  const isEffectCallback = isEffect(node.parent) && node.parent.arguments[0] === node;
  return (isEffectCallback && FUNCTION_TYPES.has(node.type)) || isInsideEffect(node.parent);
};
