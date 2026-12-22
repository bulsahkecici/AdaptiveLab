import { expect, it } from "vitest";
import { decimals } from "../src/services/format";

it("shows no minus sign on a value that rounds to zero", () => {
  expect(decimals(-0.0004)).toBe("0.000");
  expect(decimals(-0.0006)).toBe("-0.001");
  expect(decimals(-10)).toBe("-10.000");
});
