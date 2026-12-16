import { directory, pages } from '../agent-docs';

export async function GET() {
  return directory(await pages());
}
