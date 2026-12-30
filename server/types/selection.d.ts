import type { Stale, WorkspaceData } from "./app";
import type { History, Measurement, MeasurementStatus } from "./measurements";

export interface StepRange {
  first: number;
  last: number;
}

export interface Sample {
  step: string;
  attempt?: string | null;
  seq?: string | null;
  ordinal?: string | null;
  occurrence?: boolean;
}

export type StepReading<T> =
  | { status: "ambiguous" | "unknown", item?: never, before?: never, after?: never }
  | { status: MeasurementStatus, item: T, before?: never, after?: never }
  | { status: "no_sample" | "unknown", item?: never, before: string | null, after: string | null };

export type InspectionBasis = NonNullable<ReturnType<typeof import("../ui/js/logic/selection.js").inspectionBasis>>;

export interface InspectionPoint {
  run: string;
  rank: number;
  sample: Sample;
  launch?: string | number;
  group?: string;
  contributors?: import("./experts").ExpertContributor[];
  members?: { rank: number; attempt: string; basis?: InspectionBasis | null }[];
  generation?: string;
  revision?: number;
  history?: History;
  occurrence?: string;
  neighborOf?: string;
  finding?: true;
  removed?: true;
  id?: string;
  entity?: string | null;
  source?: string | null;
  series?: string;
  basis?: InspectionBasis | null;
  latest?: boolean;
  resolveAttempt?: boolean;
  pending?: boolean;
  stale?: boolean;
  displaced?: boolean;
  origin?: InspectionPoint;
  peerLaunch?: string;
  at?: number;
  status?: MeasurementStatus | "ambiguous" | "unknown" | "scanning";
  reading?: number | string | null;
  item?: Measurement;
  available?: boolean;
  value?: string;
  position?: string;
  text?: string;
  expansion?: string | null;
}

export interface Selection {
  pin?: InspectionPoint | null;
  previous?: InspectionPoint;
  preview?: InspectionPoint | null;
  following?: boolean;
}

export interface Peer {
  rank: number;
  attempt: string;
  id: string;
  generation: string;
  token?: string;
  launch?: string | number;
  group?: string;
}

type ClearAction = "invalidate" | "dismiss" | "escape";
type PointAction = "follow" | "live" | "preview" | "pin" | "move";
export type SelectionAction = ClearAction | PointAction;
export type LoadPoint = (point: InspectionPoint, signal: AbortSignal) => Promise<InspectionPoint | null | undefined>;
export type LocatePoint = (signal: AbortSignal) => Promise<InspectionPoint | null | undefined>;

export interface Inspection {
  readonly ready: boolean;
  readonly canFollow: boolean;
  current(): Selection;
  history(run: string, generation: string, targets: readonly InspectionPoint[]): () => void;
  watch(draw: (state: Selection) => void): () => void;
  choose(action: ClearAction): void;
  choose(action: PointAction, point: InspectionPoint, load?: LoadPoint): void | Promise<void>;
  hover(point: InspectionPoint, load?: LoadPoint): void | (() => void);
  reconcilePreview(previous: InspectionPoint, next: InspectionPoint | null): void;
  cancel(abandon?: boolean): void;
  observe(data: WorkspaceData, failed?: Stale | null): void;
  seek(locate: LocatePoint, load: LoadPoint): Promise<void>;
  begin(pending?: () => boolean): AbortSignal;
  peer?: Peer | null;
}
