const STEPS = [1, 1.5, 2, 2.5, 3, 4, 5, 6.5, 8, 10] as const;
const LABEL_HEADROOM = 1.08;

export const evenTicks = (values: readonly number[], intervals = 4, wholeNumbers = false): number[] => {
  const target = (Math.max(0, ...values) * LABEL_HEADROOM) / intervals;
  if (target <= 0) return Array.from({ length: intervals + 1 }, (_, i) => i);
  const magnitude = 10 ** Math.floor(Math.log10(target));
  const step = (STEPS.find((candidate) => candidate * magnitude >= target) ?? 10) * magnitude;
  const interval = wholeNumbers ? Math.ceil(step) : step;
  return Array.from({ length: intervals + 1 }, (_, i) => i * interval);
};
