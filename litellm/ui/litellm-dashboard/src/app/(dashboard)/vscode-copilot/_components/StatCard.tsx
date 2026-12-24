import type { ReactNode } from "react";

import { Card, CardContent } from "@/components/ui/card";

export default function StatCard({ value, label, aside }: { value: ReactNode; label: string; aside?: ReactNode }) {
  return (
    <Card size="sm" role="group" aria-label={label}>
      <CardContent>
        <div className="flex items-baseline gap-2">
          <span className="text-2xl font-semibold tracking-tight tabular-nums">{value}</span>
          {aside}
        </div>
        <p className="mt-1 text-sm text-muted-foreground">{label}</p>
      </CardContent>
    </Card>
  );
}
