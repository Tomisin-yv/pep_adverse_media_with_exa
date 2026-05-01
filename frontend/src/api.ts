import axios from "axios";
import { ScreeningRequest, ScreeningResponse } from "./types";

const api = axios.create({
  baseURL: import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8001/api/v1",
});

/**
 * Submit a screening request to the backend API.
 * Performs a synchronous, live PEP and adverse media screening.
 * 
 * @param payload Screening parameters like name/query, country, and date range
 * @returns Contracted ScreeningResponse
 */
export async function screenEntity(payload: ScreeningRequest) {
  const { data } = await api.post<ScreeningResponse>("/screening/screen", payload, {
    headers: {
      "x-user-id": "demo-user",
    },
  });
  return data;
}
