import path from "node:path";
import { RuleTester } from "eslint";
import tseslint from "typescript-eslint";

const tsconfigRootDir = path.resolve(import.meta.dirname, "../..");

export const typedFile = path.join(tsconfigRootDir, "rule-tester.tsx");

export const typedRuleTester = new RuleTester({
  languageOptions: {
    parser: tseslint.parser,
    parserOptions: { projectService: { allowDefaultProject: ["rule-tester.tsx"] }, tsconfigRootDir },
  },
} as never);
