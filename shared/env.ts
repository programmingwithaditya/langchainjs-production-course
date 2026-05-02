import "dotenv/config";

export function requiredEnv(name: string): string {
  const value = process.env[name];
  if (!value) {
    throw new Error(`Environment variable not found: ${name}`);
  }
  return value;
}
