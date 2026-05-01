import { FormEvent, useState } from "react";
import { useMutation } from "@tanstack/react-query";
import { screenEntity } from "./api";
import { AdverseMediaItem, PepResult, ScreeningRequest, ScreeningResponse } from "./types";

const initialState: ScreeningRequest = {
  query: "",
  country: "",
  start_date: "",
  end_date: "",
};

/**
 * Main application component.
 * Renders the screening request form and handles submission of data to the backend API.
 */
function App() {
  const [form, setForm] = useState<ScreeningRequest>(initialState);
  const mutation = useMutation({
    mutationFn: screenEntity,
  });

  const updateField = (field: keyof ScreeningRequest, value: string) => {
    setForm((current) => ({ ...current, [field]: value }));
  };

  const onSubmit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    mutation.mutate({
      query: form.query.trim(),
      country: form.country?.trim() || undefined,
      start_date: form.start_date || undefined,
      end_date: form.end_date || undefined,
    });
  };

  return (
    <div className="min-h-screen bg-paper text-ink">
      <div className="mx-auto grid max-w-7xl gap-8 px-6 py-10 xl:grid-cols-[420px_minmax(0,1fr)]">
        <section className="rounded-lg border border-mist bg-white p-6 shadow-sm">
          <div className="mb-6">
            <h1 className="text-3xl font-semibold tracking-normal">Screening Workbench</h1>
            <p className="mt-2 text-sm text-steel">
              Query a person and return the contracted PEP and adverse media payloads from the live screening API.
            </p>
          </div>

          <form className="grid gap-5" onSubmit={onSubmit}>
            <label className="grid gap-2 text-sm">
              <span>Query</span>
              <input className="field" required value={form.query} onChange={(e) => updateField("query", e.target.value)} />
            </label>

            <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-1">
              <label className="grid gap-2 text-sm">
                <span>Country</span>
                <input className="field" placeholder="e.g. ZM" value={form.country} onChange={(e) => updateField("country", e.target.value.toUpperCase())} />
              </label>
              <label className="grid gap-2 text-sm">
                <span>Start date</span>
                <input className="field" type="date" value={form.start_date} onChange={(e) => updateField("start_date", e.target.value)} />
              </label>
              <label className="grid gap-2 text-sm md:col-span-2 xl:col-span-1">
                <span>End date</span>
                <input className="field" type="date" value={form.end_date} onChange={(e) => updateField("end_date", e.target.value)} />
              </label>
            </div>

            <div className="flex flex-wrap items-center gap-4">
              <button className="rounded-md bg-ink px-4 py-2 text-sm font-medium text-white disabled:opacity-50" disabled={mutation.isPending} type="submit">
                {mutation.isPending ? "Screening..." : "Run screening"}
              </button>
              <p className="text-xs text-steel">
                This system is an intelligence enrichment tool, not a licensed AML/KYC database. Results must not be used as the sole basis for compliance decisions.
              </p>
            </div>
          </form>
        </section>

        <ResultPanel result={mutation.data} error={mutation.error as Error | null} />
      </div>
    </div>
  );
}

/**
 * Renders the screening results including PEP and Adverse Media details.
 * Also handles loading, error, and empty states.
 */
function ResultPanel({ result, error }: { result?: ScreeningResponse; error: Error | null }) {
  if (error) {
    return <div className="rounded-lg border border-alert/30 bg-white p-6 text-sm text-alert">{error.message}</div>;
  }

  if (!result) {
    return (
      <div className="rounded-lg border border-mist bg-white p-6 text-sm text-steel shadow-sm">
        Contracted `pep` and `adverse_media` results will render here after a live screening run.
      </div>
    );
  }

  return (
    <div className="space-y-4">
      <PepCard pep={result.pep} />
      <AdverseCard adverse={result.adverse_media} />
    </div>
  );
}

/**
 * Display component for Politically Exposed Person (PEP) screening results.
 */
function PepCard({ pep }: { pep: PepResult }) {
  return (
    <section className="rounded-lg border border-mist bg-white p-6 shadow-sm">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h2 className="text-xl font-semibold">{pep.name}</h2>
          <p className="mt-1 text-sm text-steel">{pep.country || "Unknown country"} {pep.state ? `• ${pep.state}` : ""}</p>
        </div>
        <div className={`rounded-md px-3 py-1 text-xs font-medium uppercase ${pep.is_pep ? "bg-alert text-white" : "bg-steel text-white"}`}>
          {pep.is_pep ? pep.pep_level : "Not PEP"}
        </div>
      </div>

      <div className="mt-5 grid gap-3 md:grid-cols-2 xl:grid-cols-3 text-sm text-steel">
        <div>Gender: {pep.gender.value || "Unknown"}</div>
        <div>Age: {pep.age.value || "Unknown"}</div>
        <div>Status: {pep.alive_or_deceased.status || "Unknown"}</div>
        <div>DOB: {pep.date_of_birth || "Unknown"}</div>
        <div>Association: {pep.pep_association ? "Associated PEP" : "Direct / none"}</div>
        <div>Recency: {pep.information_recency || "Unknown"}</div>
      </div>

      <div className="mt-6 grid gap-4 xl:grid-cols-2">
        <DetailList title="Current Positions" items={pep.current_positions} empty="No current positions captured" />
        <DetailList title="Previous Positions" items={pep.previous_positions} empty="No previous positions captured" />
        <DetailList title="Reasons" items={pep.reason} empty="No reasoning captured" />
        <DetailList title="Links" items={pep.links} empty="No source links captured" linkify />
      </div>

      <div className="mt-6 rounded-lg bg-paper p-4">
        <h3 className="text-sm font-semibold uppercase text-steel">Raw Contract Object</h3>
        <pre className="mt-3 overflow-x-auto text-xs leading-6 text-steel">{JSON.stringify(pep, null, 2)}</pre>
      </div>
    </section>
  );
}

/**
 * Display component for Adverse Media screening results.
 */
function AdverseCard({ adverse }: { adverse: ScreeningResponse["adverse_media"] }) {
  return (
    <section className="rounded-lg border border-mist bg-white p-6 shadow-sm">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h2 className="text-xl font-semibold">Adverse Media</h2>
          <p className="mt-1 text-sm text-steel">{adverse.query}</p>
        </div>
        <div className="rounded-md bg-steel px-3 py-1 text-xs font-medium uppercase text-white">{adverse.status}</div>
      </div>

      <div className="mt-5 grid gap-3 text-sm text-steel md:grid-cols-3">
        <div>Total items: {adverse.total}</div>
        <div>Weighted score: {adverse.weighted_score}</div>
        <div>Reason: {adverse.reason || "None"}</div>
      </div>

      <div className="mt-6 space-y-3">
        {adverse.media.length ? adverse.media.map((item, index) => <MediaItemCard item={item} key={`${item.source}-${index}`} />) : (
          <div className="rounded-lg bg-paper p-4 text-sm text-steel">No adverse media items were returned.</div>
        )}
      </div>

      <div className="mt-6 rounded-lg bg-paper p-4">
        <h3 className="text-sm font-semibold uppercase text-steel">Raw Contract Object</h3>
        <pre className="mt-3 overflow-x-auto text-xs leading-6 text-steel">{JSON.stringify(adverse, null, 2)}</pre>
      </div>
    </section>
  );
}

function MediaItemCard({ item }: { item: AdverseMediaItem }) {
  return (
    <article className="rounded-lg border border-mist p-4">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h3 className="text-sm font-semibold text-ink">{item.headline || "Untitled media item"}</h3>
          <p className="mt-1 text-xs text-steel">{item.source} {item.date ? `• ${item.date}` : ""}</p>
        </div>
        <div className="rounded-md bg-paper px-2 py-1 text-xs font-medium text-steel">{item.inferring}</div>
      </div>
      <p className="mt-3 text-sm text-steel">{item.excerpt || "No excerpt provided."}</p>
      <div className="mt-3 flex flex-wrap gap-2 text-xs text-steel">
        <span className="rounded bg-paper px-2 py-1">Score {item.score}</span>
        <span className="rounded bg-paper px-2 py-1">{item.language || "Unknown language"}</span>
        <span className="rounded bg-paper px-2 py-1">{item.country || "Unknown country"}</span>
      </div>
    </article>
  );
}

function DetailList({
  title,
  items,
  empty,
  linkify = false,
}: {
  title: string;
  items: string[];
  empty: string;
  linkify?: boolean;
}) {
  return (
    <div className="rounded-lg bg-paper p-4">
      <h3 className="text-sm font-semibold uppercase text-steel">{title}</h3>
      {items.length ? (
        <ul className="mt-3 grid gap-2 text-sm text-steel">
          {items.map((item) => (
            <li key={item} className="break-words">
              {linkify ? <a className="text-ink underline" href={item} rel="noreferrer" target="_blank">{item}</a> : item}
            </li>
          ))}
        </ul>
      ) : (
        <p className="mt-3 text-sm text-steel">{empty}</p>
      )}
    </div>
  );
}

export default App;
