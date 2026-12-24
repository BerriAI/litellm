import { useEffect, useState } from "react";

import type { Guardrail } from "@/components/guardrails/types";
import { getUsableGuardrailsList } from "@/components/networking";

export const useGuardrailList = (accessToken: string | null) => {
  const [guardrails, setGuardrails] = useState<readonly Guardrail[]>([]);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    if (!accessToken) return;
    const load = async () => {
      setLoading(true);
      try {
        const response = await getUsableGuardrailsList(accessToken);
        if (response.guardrails) setGuardrails(response.guardrails);
      } catch (error) {
        console.error("Failed to fetch guardrails:", error);
      } finally {
        setLoading(false);
      }
    };
    void load();
  }, [accessToken]);

  const names = guardrails.flatMap((guardrail) => (guardrail.guardrail_name ? [guardrail.guardrail_name] : []));
  return { guardrails, names, loading };
};
