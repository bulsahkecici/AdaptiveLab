export default function ErrorNote({ message }: { message: string }) {
  return message ? (
    <p role="alert" className="mb-6 max-w-3xl rounded border border-bad px-3.5 py-2.5 text-sm text-bad">{message}</p>
  ) : null;
}
