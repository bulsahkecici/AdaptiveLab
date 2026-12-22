import { ReactNode, useEffect } from "react";

type Props = { title: string; lead?: ReactNode; actions?: ReactNode; children?: ReactNode };

/** Title, one line on what the page answers, and its main action. */
export default function Page({ title, lead, actions, children }: Props) {
  useEffect(() => {
    document.title = `${title} · AdaptiveLab`;
  }, [title]);
  return (
    <>
      <header className="mb-8 flex flex-wrap items-start justify-between gap-x-8 gap-y-4">
        <div className="max-w-2xl">
          <h2 className="text-[28px]">{title}</h2>
          {lead && <p className="mt-1.5 text-muted">{lead}</p>}
        </div>
        {actions && <div className="flex flex-wrap items-center gap-2 pt-0.5">{actions}</div>}
      </header>
      {children}
    </>
  );
}

export function Section({ title, note, children, className = "" }: { title: string; note?: ReactNode; children: ReactNode; className?: string }) {
  return (
    <section className={`min-w-0 ${className}`}>
      <h3 className="text-[17px]">{title}</h3>
      {note && <p className="mt-1 max-w-2xl text-sm text-muted">{note}</p>}
      <div className="mt-4">{children}</div>
    </section>
  );
}

/** Tables scroll inside themselves on a narrow screen. */
export const TableWrap = ({ children }: { children: ReactNode }) => <div className="relative overflow-x-auto">{children}</div>;
