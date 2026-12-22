import { ButtonHTMLAttributes } from "react";

type Props = ButtonHTMLAttributes<HTMLButtonElement> & { quiet?: boolean; danger?: boolean };

export default function Button({ quiet, danger, className = "", ...props }: Props) {
  const look = danger ? "btn-danger" : quiet ? "btn-quiet" : "";
  return <button type="button" {...props} className={`btn ${look} ${className}`} />;
}
