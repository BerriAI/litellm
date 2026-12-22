export function ChangeValue(props: { value: unknown } | { json: string }) {
  return (
    <pre className="max-h-64 overflow-auto rounded-md bg-muted p-3 text-xs whitespace-pre-wrap break-all">
      {"json" in props ? props.json : JSON.stringify(props.value, null, 2)}
    </pre>
  );
}
