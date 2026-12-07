const SUBSCRIPTION_CALL_TYPE = "antigravity_subscription_list_price_estimate";

export function clientCredentialMode(subscription: boolean, virtualKey: unknown) {
  if (subscription) return "subscription";
  return virtualKey === true ? "apiKey" : "gateway";
}

export function isSubscriptionCall(callType: string) {
  return callType === SUBSCRIPTION_CALL_TYPE;
}

export function isUnknownSubscriptionPrice(callType: string, priceUnknown: unknown) {
  return isSubscriptionCall(callType) && priceUnknown === true;
}
