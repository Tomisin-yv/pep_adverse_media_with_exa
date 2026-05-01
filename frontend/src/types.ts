export type ScreeningRequest = {
  query: string;
  country?: string;
  start_date?: string;
  end_date?: string;
};

export type PepImage = {
  url: string;
  confidence: string;
  description: string;
  source: {
    link: string;
    name: string;
  };
};

export type PepResult = {
  name: string;
  gender: {
    value: string;
    confidence: string;
  };
  middle_name: string;
  aliases: string[];
  other_names: string[];
  is_pep: boolean;
  pep_level: string;
  organisation_or_party: string;
  current_positions: string[];
  previous_positions: string[];
  date_of_birth: string;
  age: {
    value: string;
    confidence: string;
  };
  education: Array<{
    degree: string;
    certification: string;
    institution: string;
    graduation_date: string;
    source: string;
  }>;
  relatives: string[];
  associates: string[];
  state: string;
  country: string;
  reason: string[];
  alive_or_deceased: {
    status: string;
    date_of_death: string;
  };
  pep_association: boolean;
  basis_for_pep_association: string;
  links: string[];
  information_recency: string;
  image: PepImage[];
  additional_information: {
    linkedin_profile: Record<string, unknown>;
    instagram_profile: Record<string, unknown>;
    facebook_profile: Record<string, unknown>;
    twitter_profile: Record<string, unknown>;
    notable_achievements: string[];
  };
  titles: string[];
};

export type AdverseMediaItem = {
  date: string;
  source: string;
  headline: string;
  excerpt: string;
  score: number;
  inferring: string;
  tags: Array<[string, number]>;
  language: string;
  persons: string[];
  organizations: string[];
  country: string;
};

export type AdverseMediaResult = {
  query: string;
  total: number;
  media: AdverseMediaItem[];
  weighted_score: number;
  reason: string;
  status: string;
};

export type ScreeningResponse = {
  pep: PepResult;
  adverse_media: AdverseMediaResult;
};
