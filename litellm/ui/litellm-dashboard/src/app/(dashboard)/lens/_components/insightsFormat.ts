import { formatUsd } from "@/app/(dashboard)/usage/_components/components/overview/overviewData";

const compactNumber = Intl.NumberFormat("en-US", { notation: "compact", maximumFractionDigits: 2 });
const SIGNED = { minimumFractionDigits: 1, maximumFractionDigits: 1, signDisplay: "exceptZero" } as const;
const signedNumber = Intl.NumberFormat("en-US", { ...SIGNED, style: "percent" });

export const exactUsd = (value: number): string =>
  value > 0 && value < 0.01 ? `$${value.toPrecision(3)}` : formatUsd(value);

export const headlineUsd = (value: number): string => (value >= 10_000 ? formatUsd(value, 0) : exactUsd(value));

export const wholeUsd = (value: number): string => (value > 0 && value < 10 ? exactUsd(value) : formatUsd(value, 0));

export const formatTokens = (value: number): string => compactNumber.format(value);

export const formatCount = (value: number): string => value.toLocaleString("en-US");

export const formatPercent = (share: number, digits = 1): string => `${(share * 100).toFixed(digits)}%`;

export const signedChange = (value: number, previous: number): string => signedNumber.format(value / previous - 1);
