import type { CatalogPage, Measurement, RecordDescriptor, SamplePage } from "./measurements";

export type RecoverySpanWire = {
  rank: number; attempt: string; order: number | null;
  order_state: "recorded" | "not_checked" | "read_error" | "unlisted";
  first_step: string | null; last_step: string | null; cutoff: string | null; scalar: boolean;
};
export type RecoveryCatalog = Pick<CatalogPage, "generation" | "scan_complete" | "missing_ranges" |
  "missing_omitted" | "next_page_token"> & {
  run_id: string;
  items: RecordDescriptor[];
  spans: RecoverySpanWire[];
  spans_omitted: number;
  setup_state: "available" | "not_checked" | "read_error";
  setup: unknown;
};
export type RecoveryPage = Omit<SamplePage, "items"> & {
  request_token?: string | null;
  items: (Measurement & { training_index?: string | null })[];
};
export type ComponentComparison = {
  kind: "save" | "load"; name: string; slot: string; event_id: string;
  parent: { rank: number; attempt: string; event_id: string } | null;
  result: Exclude<import("./recovery").RecoveryComponent["result"], ""> | null;
  attached_steps: Record<"saved" | "loaded" | "post", string | null>;
} & Record<"saved" | "loaded" | "post", Record<string, unknown> | null>;
export type RecoveryInput = {
  comparisons?: import("./calculations").CalculationPage;
  run: string; generation: string; catalog: RecoveryCatalog; pages: RecoveryPage[];
  incompleteIds?: string[]; partial?: boolean;
};
export type RecoveryCursor = { run: string; catalog: RecoveryCatalog; offset: number; token?: string };
export type RecoveryResult = { unchanged: true } | (RecoveryInput & { next: RecoveryCursor | null });
