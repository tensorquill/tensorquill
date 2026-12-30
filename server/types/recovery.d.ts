import type { Manifest } from "./api";
import type { InspectionPoint } from "./selection";

export type RecoveryComponent = {
  name: string; slot: string; saved: string; loaded: string; post: string;
  result: "" | "verified" | "mismatch" | "incompatible" | "unverified";
  details: [string, string][];
};
export type RecoveryRow = {
  key: string; target: InspectionPoint; rank: number; attempt: string; ordinal: string; kind: "save" | "load";
  eventId: string; attached: string; position: string; savedPosition: string; displaced: boolean | null;
  receipt: "" | "completed" | "failed" | "conflict" | "pending";
  link: "" | "confirmed" | "failed" | "pending" | "conflict" | "unknown" | "missing";
  parentKey: string | null; candidates: string[]; components: RecoveryComponent[]; details: [string, string][];
};
export type RecoverySpan = {
  resumeStep?: string; band?: { from: number; to: number; rollback?: number; resume?: number };
  rank: number; attempt: string; range: string; rollback: string; displaced: boolean | null; order: string; resume: string;
};
export type SetupField = { name: string; state: string; value: string; expanded?: string; basis: string; reason: string };
export type SetupStart = { attempt: string; scope: string; fields: SetupField[]; omitted: string[] };
export type SetupComparison = {
  before: string; after: string; same: number; changed: number; notComparable: number;
  fields: { name: string; before: string; after: string; beforeExpanded?: string; afterExpanded?: string; result: "same" | "changed" | "not_comparable" }[];
};
export type SetupEvidence = {
  manifest: Manifest | null;
  starts: SetupStart[]; comparisons: SetupComparison[]; omitted: string[]; incomplete: boolean; reason: string;
};
export type RecoveryEvidence = {
  run: string; generation: string; rows: RecoveryRow[]; spans: RecoverySpan[]; gaps: string[]; complete: boolean; setup: SetupEvidence;
};
