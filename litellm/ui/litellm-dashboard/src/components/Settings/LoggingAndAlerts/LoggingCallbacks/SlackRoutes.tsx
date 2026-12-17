import type { ParseKeys } from "i18next";
import { useTranslation } from "react-i18next";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Switch } from "@/components/ui/switch";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import type { AlertType } from "./schema";

type Props = {
  labels: Partial<Record<AlertType, ParseKeys>>;
  active: AlertType[];
  premium: boolean;
  routes: Record<string, string | string[]>;
  fallback: string;
  onToggle: (key: AlertType) => void;
  onChange: (key: AlertType, value: string) => void;
};

export function SlackRoutes({ labels, active, premium, routes, fallback, onToggle, onChange }: Props) {
  const { t } = useTranslation();
  return (
    <Table>
      <TableHeader>
        <TableRow>
          <TableHead />
          <TableHead />
          <TableHead>{t("loggingAndAlerts.alertTypes.columns.webhookUrl")}</TableHead>
        </TableRow>
      </TableHeader>
      <TableBody>
        {(Object.keys(labels) as AlertType[]).map((key) => {
          const route = routes[key];
          const change = (event: React.FormEvent<HTMLInputElement>) => {
            if (!Array.isArray(route)) onChange(key, event.currentTarget.value);
          };
          return (
            <TableRow key={key}>
              <TableCell>
                {key === "region_outage_alerts" && !premium ? (
                  <Button className="flex items-center justify-center">
                    <a href="https://forms.gle/W3U4PZpJGFHWtHyA9" target="_blank" rel="noreferrer">
                      {t("loggingAndAlerts.alertTypes.enterpriseFeature")}
                    </a>
                  </Button>
                ) : (
                  <Switch
                    aria-labelledby={`alert-type-${key}`}
                    checked={active.includes(key)}
                    onCheckedChange={() => onToggle(key)}
                  />
                )}
              </TableCell>
              <TableCell className="whitespace-normal break-words">
                <label id={`alert-type-${key}`} htmlFor={`alert-webhook-${key}`}>
                  {t(labels[key]!)}
                </label>
              </TableCell>
              <TableCell>
                <Input
                  id={`alert-webhook-${key}`}
                  name={key}
                  type="password"
                  readOnly={Array.isArray(route)}
                  defaultValue={route ?? fallback}
                  onInput={change}
                  onChange={change}
                />
              </TableCell>
            </TableRow>
          );
        })}
      </TableBody>
    </Table>
  );
}
