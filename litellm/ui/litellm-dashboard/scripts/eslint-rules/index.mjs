import noLargeInlineObjectArg from "./no-large-inline-object-arg.mjs";
import noLongConditionChain from "./no-long-condition-chain.mjs";
import noComplexJsxArrow from "./no-complex-jsx-arrow.mjs";
import filenamePascalCase from "./filename-pascal-case.mjs";
import noNoopHoverVariant from "./no-noop-hover-variant.mjs";
import noAdHocZIndex from "./no-ad-hoc-z-index.mjs";
import noArbitraryDesignValue from "./no-arbitrary-design-value.mjs";
import requireShouldDirty from "./require-should-dirty.mjs";
import noFormValueMutation from "./no-form-value-mutation.mjs";
import noFormWriteInEffect from "./no-form-write-in-effect.mjs";

const plugin = {
  rules: {
    "no-large-inline-object-arg": noLargeInlineObjectArg,
    "no-long-condition-chain": noLongConditionChain,
    "no-complex-jsx-arrow": noComplexJsxArrow,
    "filename-pascal-case": filenamePascalCase,
    "no-noop-hover-variant": noNoopHoverVariant,
    "no-ad-hoc-z-index": noAdHocZIndex,
    "no-arbitrary-design-value": noArbitraryDesignValue,
    "require-should-dirty": requireShouldDirty,
    "no-form-value-mutation": noFormValueMutation,
    "no-form-write-in-effect": noFormWriteInEffect,
  },
};

export default plugin;
