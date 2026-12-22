export const count = (value: number) => value.toLocaleString("en-US");
export const percent = (value: number, digits = 0) => `${(value * 100).toFixed(digits)}%`;
/** Fixed decimals, without the minus sign that rounding leaves on a tiny negative number. */
export const decimals = (value: number, digits = 3) => value.toFixed(digits).replace(/^-(?=[0.]+$)/, "");
export const words = (text: string) => text.replace(/_/g, " ");
export const sentence = (text: string) => words(text).replace(/^./, (letter) => letter.toUpperCase());

/** One name and one colour per offer, in a fixed order, wherever offers appear. */
export const OFFERS = [
  { id: "no_discount", name: "No discount", color: "var(--offer-none)" },
  { id: "free_shipping", name: "Free shipping", color: "var(--offer-shipping)" },
  { id: "discount_10", name: "10% off", color: "var(--offer-discount)" },
  { id: "loyalty_reward", name: "Loyalty reward", color: "var(--offer-loyalty)" },
  { id: "next_purchase_coupon", name: "Next-purchase coupon", color: "var(--offer-coupon)" },
];
export const offerName = (id: string) => OFFERS.find((offer) => offer.id === id)?.name ?? sentence(id);
